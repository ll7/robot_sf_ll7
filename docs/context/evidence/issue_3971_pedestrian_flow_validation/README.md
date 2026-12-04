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

## PATCAL development calibration study (#10554)

### Diagnostic results

**No tested setting met all five #10550 diagnostic criteria.** The lane
cut is defined by the repository and the circulation screen is defined by
the study. Their scope is the measured two-sided index and sustained four-quadrant rotation.

**Speed–density.** The default forward speed was 0.558–0.568 m/s
(`v/v0` 0.858–0.874) at the three highest occupied densities.
Only the 1.197 and 1.440 people/m² cells supported a Seyfried comparison.
Their deficits to the lower bound were 0.230 [0.215, 0.244] and
0.100 [0.097, 0.102] m/s, respectively. The 0.943 people/m² cell was
outside the density domain. The default's speed cap is 0.65 m/s.

At the tested 0.90 m/s target with zero spread, the original-corridor
point at 1.281 [1.275, 1.287] people/m² fell inside the Seyfried envelope
post hoc. Its forward speed was 0.796 [0.793, 0.799] m/s
(`v/v0` 0.884 [0.881, 0.888]) and its Weidmann difference was
−0.115 [−0.119, −0.111] m/s. The factorial selected this speed after
the one-factor screen. In the original corridor at about 1.27 people/m²,
the 0.90 ± 0.26 m/s arms with default repulsion were near the lower
Seyfried boundary. Differences to the lower bound were
−0.014 [−0.033, 0.004] m/s with legacy walls and 0.014 [−0.004, 0.032] m/s
with body-edge walls. Those cells were 0.182 and 0.154 m/s below Weidmann,
respectively. Across both corridor lengths, four tested 0.90 m/s cells
met the envelope criterion. No setting met it across all density targets.

**Stationarity check.** Each episode contributed a late-minus-early
difference using 6.5–10 s and 3–6.5 s. The reported intervals are
pointwise. Density fell after warm-up in all six original default
cells. At the in-band 0.90 m/s point it fell by 0.361 [0.345, 0.376]
people/m² and speed fell by 0.028 [0.023, 0.034] m/s. The extended
lattice changes the supply of walkers. Across the 27 extended cells, 10 density-difference
intervals and five speed-difference intervals excluded zero. At default,
the three density-difference intervals spanned zero, while two speed
intervals resolved an increase of 0.007–0.009 m/s.
Treat the finite-window means as transient, including when a point
falls inside a published envelope.
In the fully comparable extended 1.34 ± 0.26 m/s cells, forward speed
was 1.158–1.249 m/s and `v/v0` was 0.874–0.935. The absolute overshoot
therefore coexists with speeds below the assigned drive targets.

**Head-on disc clearance.** At default, all pairs passed and departed, met
the 0.10 m deflection check, and remained inside the corridor. The only
failed encounter component was continuous disc clearance. Every episode
overlapped at both the 0.80 m `ped_radius` collision diameter and the 0.70 m
force-model diameter. The mean closest distance by offset was 0.558–0.610 m.
All 40 non-centred pairs swapped sides at default, and all 40 swapped sides
at angular exponent 1. At the 0.60 m offset their signed passing gaps
averaged −0.559 m and −0.785 m, respectively. A centred start has no
reference side.

The angular-exponent-1 arm cleared the 0.80 m disc in 10/10 centred
episodes. Every non-centred cell that met the fixed-disc criterion stayed
on the starting sides in all 10 replicates. This includes relative-velocity
weight 1 at 0.45–0.60 m, body-edge walls at 0.30–0.60 m and half the legacy
wall factor at 0.60 m. Those cells each cleared the disc in 10/10
[72.2%, 100%]. The broadest factorial arm (0.90 ± 0.26 m/s, social factor
10.2, body-edge walls) cleared it in 9/10 [59.6%, 98.2%] at 0.15 m
and 10/10 at 0.30–0.60 m. At zero offset it cleared in 1/10 [1.8%, 40.4%].
No arm cleared at every offset. The 0.80 m convention comes from simulation
collision accounting, and the soft pair force does not enforce it.
In the original radius sweep, scoring at 0.25 m gave 10/10 clearances
at each offset while retaining the same distances and deflections.
At 0.30 m only the zero-offset cell met the criterion.

**Exit front and speed dependence.** A convex upstream front met the
curvature-plus-concentration criterion at all four widths with
1.34 ± 0.26 m/s under the default wall and repulsion settings. The 0.8 m
default queue stayed blocked. It averaged 0.40 [0.19, 0.61] directed
centre crossings out of 40, with zero crossings in 19/30 episodes. With
faster drive, that opening averaged 13.97 [13.55, 14.39] crossings and
24/30 [62.7%, 90.5%] front hits. The three wider doors each had 30/30
[88.6%, 100%] hits. At 2.4 m, the default 29/30 front hits fell to 0/30
with the jambs removed and to 0/30 with the pedestrian force off, in
matched controls on the development stack. With pedestrian repulsion
off, walkers clustered near the shared aperture-plane goal and made
zero crossings. In the jamb-free control, an average of 37.63 out of 40
walkers crossed the aperture plane. With zero spread at 2.4 m,
front hits fell from 21/30 [52.1%, 83.3%] at 1.34 m/s to 7/30
[11.8%, 40.9%] at 1.55 m/s. The detector
measures front geometry and concentration. The decline at higher drive
shows why it cannot stand in for the reported onset of clogging above
about 1.5 m/s in the escape model. The goal on the aperture plane limits
crossings to passage through that plane.
[Helbing, Farkas and Vicsek](https://arxiv.org/abs/cond-mat/0009448)

**Lanes.** Every cell fell short of the repository's `LANE_SEGREGATION_CLEAR`
criterion, which requires the lower confidence bound of its two-sided
index to exceed 0.50. Symmetric alternating lanes can give near-zero
correlation, so this cut describes only the two-sided index. At default,
overlap-conditioned six-band purity was 0.480–0.620 versus 0.175–0.207
in matched force-off corridors. Paired purity increased in each of the
four geometries. In the 16 × 3.5 m corridor with social factor 10.2, the
index was 0.522 [0.464, 0.579] versus 0.152 [0.103, 0.201] force-off, and
purity was 0.685 [0.650, 0.719] versus 0.175 [0.128, 0.222]. The paired
purity difference was 0.509 [0.448, 0.571], with 30 pairs. The results
show directional sorting within bands under these conditions.

**Crossing circulation.** Every arm returned 0/30 [0%, 11.4%] hits in
the study-defined four-quadrant rotation screen. The largest mean
coherence was 0.0048 [0.0008, 0.0088] at angular exponent 1, given a cut
of 0.15. A constructed positive control at the default 0.65 m/s cap
detected rigid rotation at ±0.20 rad/s near a 1 m radius. The 0.15 rad/s
rotation and straight-through controls stayed below the cut. For two
orthogonal streams the documented collective pattern is diagonal
striping, including chevrons. This study did not measure stripe order.
[Cividini, Appert-Rolland and Hilhorst](https://arxiv.org/abs/1209.1529)

**Bottleneck stress-test option.** Existing scenario settings can apply
`desired_speed_mean: 1.34` m/s and `desired_speed_std: 0.26` m/s with
the default 0.50 s relaxation time, pedestrian repulsion and wall law.
Limit its use to a diagnostic bottleneck stress test. It produced the
measured upstream fronts and overshot both corridor references at
comparable densities. The four fast factorial arms overshot the
Seyfried upper bound by 0.174–0.272 m/s in the seven fully comparable
extended-corridor cells, with all seven intervals above zero. The eighth
cell had seven of ten episodes in domain and a partial-sample excess
of 0.225 [0.179, 0.270] m/s. The
default-wall, default-repulsion profile also fell short of the fixed
disc, lane and circulation criteria. Profile selection under #10554
still needs provenance for a selected profile, byte-identity proof with
that profile disabled, and matched planner runs. All selection and evaluation
here use the same development roster, and no planners were run. The
[independent review](https://github.com/ll7/robot_sf_ll7/pull/10556#issuecomment-7343479139)
records the default-path equivalence check at the reviewed study head.

**Trade-offs.** Doubling pedestrian repulsion brought the narrow 16 m
corridor closer to the two-sided lane cut and improved some passing
clearances. At 1.34 ± 0.26 m/s it cut the 0.8 m front count from 24 to 8
of 30 with legacy walls, and from 25 to 3 of 30 with body-edge walls.
The broadest fixed-disc arm had 0/30 narrow front hits and fell short
of the lane cut. If an adaptation needs hard non-overlap, a continuous
contact or collision rule needs its own validation. Keep joint
calibration open under #10554.

### Hypotheses and study design

The hypotheses were written before the first simulation. Development base
`3db9299afadd314b732a23fb126080bd91455f24`, clean at checkout. The original acquisition
used the #10550 harness at `adca6891fed71c3c2e722339453c1534889b8bc3`.
The review replay uses six byte-identical scenario and measurement modules from
the corrected #10550 head, `b5f454ea6f59eebf17c5b66c57d6ea14b57803b8`.
[Corrected source modules](https://github.com/ll7/robot_sf_ll7/tree/b5f454ea6f59eebf17c5b66c57d6ea14b57803b8/tests/rsf10533_study)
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
  crowd braking may change the upstream front there. Faster discharge can also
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

#### Reference values and sweep levels

The one-factor levels are multipliers of the development defaults or
engineering probes for discrete choices and quantities with zero default
spread. The physical references below motivated selected speed, relaxation
and radius levels. The remaining levels bracket the kernel defaults for the
sensitivity screen.

| Parameter | Default | Tested levels relative to default |
| --- | --- | --- |
| Desired speed mean | 0.65 m/s | 1.38×, 1.77×, 2.06× and 2.38× (0.90, 1.15, 1.34 and 1.55 m/s) |
| Desired speed SD | 0 m/s | 0.13 and 0.26 m/s absolute |
| Relaxation time | 0.50 s | 0.5×, 1.5×, 2× |
| Social factor | 5.1 | 0.5×, 1.5×, 2× |
| Pair range `gamma` | 0.35 | 0.57×, 1.43×, 2× |
| Radius in scenario settings | 0.35 m force radius, 0.40 m collision scoring radius | 0.20, 0.25, 0.30 m absolute (0.50×, 0.625×, 0.75× for collision scoring) |
| Lateral exponent and relative-velocity weight | 2 each | Exponent 0.5× or 2×, weight 0.5×, and an angular kernel switch |
| Wall factor and law | 10, legacy law | Factor 0.5× or 2×, and two alternate laws |
| Integration step | 0.10 s | 0.5×, 0.25× |
| Integration cap | 1× drive target | 1.3×, 1.6× with the drive target fixed |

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

### Factorial and density-window follow-up

The one-factor screen selected desired speed, pedestrian repulsion strength and
wall law for a full 2×2×2 factorial. Speed was the only single intervention
that put a corridor cell inside the Seyfried envelope. Stronger pedestrian
repulsion raised passing clearances and lane indices. The body-edge wall law
improved clearance in several head-on offsets and materially changed aperture
throughput. The angular sweep also found disc clearance at individual head-on offsets.
We fixed the factorial desired-speed spread at 0.26 m/s to test the
literature-typical mean with heterogeneity. The levels were 0.90 or 1.34 m/s,
a social force factor of 5.1 or 10.2, and the legacy or body-edge exponential
wall law. Relaxation stayed at 0.50 s. The open geometry makes the wall-law
levels duplicates for crossing circulation.

In the 16 m initial corridor the faster arms drained the 5 m observation
window and largely fell outside the comparator domain. As a secondary check,
we doubled the initial lattice length to 32 m and selected populations of
120, 154 and 184 to span approximately the historical attained densities.
We kept the 4 m width, 5 m window, 3–10 s measurement period, wall segments,
native integrator and metrics. The extension adds upstream walkers and
changes the initial lattice. It tests sensitivity to supply in a finite
corridor and still differs from Seyfried's periodic single-file experiment.

### Interpreting the checks

These are pedestrian-only development diagnostics. The development base is
`3db9299afadd314b732a23fb126080bd91455f24`. The six acquisition and metric
modules match the corrected #10550 commit cited above. The runner
uses that harness's geometry, durations and default force stack and applies
the listed development settings. It holds initial speed fixed when changing mean
or spread. The desired speed is also the cap except in the isolated cap
sweep. Smaller integration steps retain the original episode duration.

| Pattern | Criterion and uncertainty |
| --- | --- |
| Speed–density | The forward mean and mean desired speed weight each pedestrian by time spent inside the occupied window. The ratio `v/v0` divides those means and uses the drive target even in the cap-only sweep. The stationarity check compares density and forward speed across 3–6.5 s and 6.5–10 s within each episode. Seyfried comparison uses the supported density and speed domain and requires both pointwise 95% Student intervals to lie inside the envelope. Weidmann is a separate point curve. |
| Head-on | The corrected criterion uses continuous clearance under the 0.80 m `ped_radius` collision convention. The 0.70 m force-radius comparison and the original encounter checks (passage, departure, at least 0.10 m lateral deflection and no corridor escape) are reported separately. Negative signed passing gap means the pair has swapped sides. |
| Exit front | A density ratio of at least 2 and convex upstream curvature in at least half the late frames give a front hit. Unique directed center crossings at the aperture and late crossing counts measure flow at the goal plane. |
| Lanes | The two-sided index is the absolute correlation of travel direction and lateral position during overlapping counterflow. The repository cut `LANE_SEGREGATION_CLEAR` requires at least 15 episodes with one second of overlap and a 95% Student lower bound above 0.50. Six-band purity uses the same eligible frames, weighting by eligible person-frames. |
| Crossing circulation | The study-defined screen requires residual transverse circulation of the same sign in four quadrants, coherence of at least 0.15 for 2 s, and at least 15 eligible episodes per cell verdict. Its score is normalized by the speed cap. |

The event verdict requires the Wilson lower bound above 0.5. For all five
checks, an unresolved interval and an ineligible cell can both appear as
`not measurable`. See the per-metric sample sizes in the checkpoint tables.
The intervals are pointwise across replicate episodes. Reuse of the same
development roster pairs the arms. Selection and evaluation use the same
roster, so the intervals offer no simultaneous coverage or held-out
confirmation.

### Benchmark implications

- Faster pedestrians and different passing paths change when the robot
  encounters a pedestrian and how much room and time it has to respond.
  ORCA uses pedestrian relative velocities and radius assumptions.
  Prediction MPC, chance-constrained MPC and guarded policies can change
  their time-to-conflict estimates, yielding, trajectory selection and
  interventions. Classic crossing, head-on, overtaking and crowded
  corridor rows are particularly exposed.
- Changed wall clearance and bottleneck throughput can alter the usable
  corridor, pedestrian queue duration and blockage. Social Force and
  other reactive planners may see different force or obstacle fields.
  Delays, timeouts, path efficiency and human discomfort can all move.
- A true radius change can move collision, near-miss and clearance metrics
  and change spawn feasibility and planner geometry. Re-scoring a smaller
  disc alone can relabel a collision on the same trajectory, as the radius
  sweep demonstrates. Any comparison needs to report the geometry used
  for both the simulator and the planner.
- This study ran no planners. It establishes candidate sensitivity axes,
  with the direction and size of planner score or rank changes unmeasured.

### Reproduce

From the repository root, run the focused replay and render its seed-free
aggregate checkpoints. The runner uses the repository development roster
and defaults to two workers.

```bash
export PYTHONPATH="$PWD:$PWD/fast-pysf"
uv run --frozen python tests/patcal_study/patcal_review.py all --out review-output --workers 2
uv run --frozen python tests/patcal_study/patcal_analysis.py --review review-output
```

The replay covers the fundamental diagram, the reservoir extension, all
previous fixed-disc-positive head-on arms and the side-swap reference arms.
It adds matched exit and lane controls and constructed crossing controls.
The other original measures remain available in the archived checkpoints
below. [Corrected diagnostic checkpoints](#corrected-diagnostic-checkpoints)

For the original acquisition, start from the historical revisions below.
From the repository root in the project environment, put the checkout's
`robot_sf` and `fast-pysf` on the Python import path. The commands below
use an explicit output directory and the repository's development roster.

```bash
export PYTHONPATH="$PWD:$PWD/fast-pysf:$PWD/tests/patcal_study"
RESULTS=study-output
mkdir -p "$RESULTS"
for sweep in baseline speed spread relaxation strength range radius anisotropy wall integration cap; do
  uv run --frozen python tests/patcal_study/patcal_run.py "$sweep" --out "$RESULTS" --workers 8
done
uv run --frozen python tests/patcal_study/patcal_analysis.py --factorial-design > "$RESULTS/factorial-design.json"
uv run --frozen python tests/patcal_study/patcal_run.py factorial --out "$RESULTS" --workers 8 --factorial "$RESULTS/factorial-design.json"
uv run --frozen python tests/patcal_study/density_check/patcal_density_check.py --out "$RESULTS" --workers 8 --factorial "$RESULTS/factorial-design.json"
```

A completed geometry cell resumes only under the matching acquisition
fingerprint. The baseline through wall used runner commit
`bb8d695b0cc68e6f8b2046b6c0200ee8a3446405`. Before the cap sweep,
`ac3ff50d9d7edf36c585ee0c1242c3a709e94889` made the isolated cap persist when
native integration refreshes cached speeds. It touches only the cap
intervention. For the original checkpoint bytes, use the corresponding
runner revision. The cap sweep ran after the correction.

### Corrected diagnostic checkpoints

Intervals are pointwise 95% Student intervals for means and Wilson intervals for event fractions. Mean rows show the contributing episode count in parentheses. A dash denotes an unavailable estimate. Signed passing gaps are relative to the starting sides. Centered starts provide no side reference. The fundamental-diagram ratio uses occupancy-weighted desired speed. Drift compares the 6.5–10 s window with the 3–6.5 s window.

<details>
<summary>fundamental · 2340 episodes</summary>

Aggregate JSON SHA-256 `6bc306ca0788f10b9cc6370dd75312b1cb1b273d24edd45bebc721bdbb6fcb27`.

**Fundamental**

| Setting | Geometry | Episodes | density m2 | forward speed m s | forward speed over v0 | late minus early density m2 | late minus early speed m s | delta lower m s | delta upper m s | delta weidmann m s | Diagnostic criterion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| development default | n10 | 10 | 0.160 [0.157, 0.162] (10) | 0.588 [0.586, 0.589] (10) | 0.904 [0.901, 0.907] (10) | -0.022 [-0.031, -0.014] (10) | 0.052 [0.044, 0.060] (10) | — (0) | — (0) | -0.752 [-0.754, -0.751] (10) | not measurable |
| development default | n100 | 10 | 1.440 [1.433, 1.447] (10) | 0.558 [0.554, 0.561] (10) | 0.858 [0.853, 0.863] (10) | -0.161 [-0.174, -0.148] (10) | -0.013 [-0.018, -0.008] (10) | -0.100 [-0.102, -0.097] (10) | -0.393 [-0.397, -0.390] (10) | -0.276 [-0.279, -0.274] (10) | not established on the experiment code |
| development default | n28 | 10 | 0.414 [0.396, 0.431] (10) | 0.601 [0.597, 0.605] (10) | 0.924 [0.918, 0.930] (10) | -0.026 [-0.043, -0.009] (10) | -0.005 [-0.014, 0.003] (10) | — (0) | — (0) | -0.720 [-0.726, -0.715] (10) | not measurable |
| development default | n46 | 10 | 0.671 [0.653, 0.688] (10) | 0.580 [0.575, 0.586] (10) | 0.893 [0.884, 0.901] (10) | -0.065 [-0.080, -0.049] (10) | -0.015 [-0.023, -0.007] (10) | — (0) | — (0) | -0.649 [-0.656, -0.643] (10) | not measurable |
| development default | n64 | 10 | 0.943 [0.938, 0.949] (10) | 0.568 [0.565, 0.572] (10) | 0.874 [0.869, 0.880] (10) | -0.082 [-0.091, -0.073] (10) | -0.005 [-0.011, 0.002] (10) | — (0) | — (0) | -0.520 [-0.526, -0.515] (10) | not measurable |
| development default | n82 | 10 | 1.197 [1.175, 1.220] (10) | 0.561 [0.556, 0.567] (10) | 0.864 [0.855, 0.872] (10) | -0.114 [-0.124, -0.104] (10) | -0.008 [-0.009, -0.006] (10) | -0.230 [-0.244, -0.215] (10) | -0.439 [-0.444, -0.433] (10) | -0.392 [-0.404, -0.380] (10) | not established on the experiment code |
| mean=0.9 | n10 | 10 | 0.149 [0.144, 0.154] (10) | 0.839 [0.839, 0.839] (10) | 0.932 [0.932, 0.933] (10) | -0.015 [-0.020, -0.011] (10) | 0.046 [0.041, 0.050] (10) | — (0) | — (0) | -0.501 [-0.501, -0.501] (10) | not measurable |
| mean=0.9 | n100 | 10 | 1.281 [1.275, 1.287] (10) | 0.796 [0.793, 0.799] (10) | 0.884 [0.881, 0.888] (10) | -0.361 [-0.376, -0.345] (10) | -0.028 [-0.034, -0.023] (10) | 0.056 [0.051, 0.060] (10) | -0.204 [-0.207, -0.201] (10) | -0.115 [-0.119, -0.111] (10) | met |
| mean=0.9 | n28 | 10 | 0.375 [0.361, 0.390] (10) | 0.843 [0.839, 0.848] (10) | 0.937 [0.932, 0.942] (10) | -0.083 [-0.111, -0.054] (10) | -0.012 [-0.021, -0.003] (10) | — (0) | — (0) | -0.485 [-0.489, -0.480] (10) | not measurable |
| mean=0.9 | n46 | 10 | 0.591 [0.575, 0.608] (10) | 0.822 [0.816, 0.827] (10) | 0.913 [0.907, 0.919] (10) | -0.161 [-0.186, -0.136] (10) | -0.014 [-0.021, -0.008] (10) | — (0) | — (0) | -0.443 [-0.449, -0.437] (10) | not measurable |
| mean=0.9 | n64 | 10 | 0.833 [0.826, 0.840] (10) | 0.814 [0.811, 0.817] (10) | 0.904 [0.901, 0.908] (10) | -0.235 [-0.249, -0.220] (10) | -0.021 [-0.028, -0.014] (10) | — (0) | — (0) | -0.334 [-0.339, -0.329] (10) | not measurable |
| mean=0.9 | n82 | 10 | 1.068 [1.050, 1.086] (10) | 0.802 [0.797, 0.806] (10) | 0.891 [0.885, 0.896] (10) | -0.302 [-0.319, -0.285] (10) | -0.020 [-0.028, -0.013] (10) | -0.079 [-0.094, -0.065] (10) | -0.198 [-0.203, -0.194] (10) | -0.220 [-0.231, -0.210] (10) | not established on the experiment code |
| mean=1.15 | n10 | 10 | 0.118 [0.111, 0.124] (10) | 1.086 [1.085, 1.087] (10) | 0.944 [0.943, 0.946] (10) | -0.072 [-0.080, -0.064] (10) | 0.032 [0.031, 0.033] (10) | — (0) | — (0) | -0.254 [-0.255, -0.253] (10) | not measurable |
| mean=1.15 | n100 | 10 | 1.036 [1.025, 1.046] (10) | 1.033 [1.030, 1.037] (10) | 0.899 [0.895, 0.902] (10) | -0.645 [-0.657, -0.634] (10) | -0.044 [-0.051, -0.038] (10) | 0.128 [0.119, 0.137] (10) | 0.033 [0.030, 0.037] (10) | -0.005 [-0.012, 0.001] (10) | not established on the experiment code |
| mean=1.15 | n28 | 10 | 0.301 [0.289, 0.313] (10) | 1.077 [1.073, 1.081] (10) | 0.937 [0.933, 0.940] (10) | -0.205 [-0.223, -0.187] (10) | -0.017 [-0.032, -0.002] (10) | — (0) | — (0) | -0.259 [-0.264, -0.255] (10) | not measurable |
| mean=1.15 | n46 | 10 | 0.464 [0.446, 0.482] (10) | 1.068 [1.062, 1.073] (10) | 0.929 [0.924, 0.933] (10) | -0.328 [-0.344, -0.313] (10) | -0.022 [-0.030, -0.014] (10) | — (0) | — (0) | -0.241 [-0.248, -0.234] (10) | not measurable |
| mean=1.15 | n64 | 10 | 0.665 [0.654, 0.675] (10) | 1.055 [1.053, 1.058] (10) | 0.917 [0.915, 0.920] (10) | -0.447 [-0.455, -0.439] (10) | -0.041 [-0.045, -0.037] (10) | — (0) | — (0) | -0.177 [-0.183, -0.172] (10) | not measurable |
| mean=1.15 | n82 | 10 | 0.860 [0.844, 0.876] (10) | 1.040 [1.036, 1.045] (10) | 0.905 [0.901, 0.909] (10) | -0.545 [-0.573, -0.517] (10) | -0.033 [-0.041, -0.024] (10) | — (0) | — (0) | -0.093 [-0.103, -0.083] (10) | not measurable |
| mean=1.34 | n10 | 10 | 0.091 [0.087, 0.095] (10) | 1.273 [1.271, 1.275] (10) | 0.950 [0.949, 0.951] (10) | -0.104 [-0.109, -0.099] (10) | 0.024 [0.020, 0.028] (10) | — (0) | — (0) | -0.067 [-0.069, -0.065] (10) | not measurable |
| mean=1.34 | n100 | 10 | 0.836 [0.822, 0.851] (10) | 1.213 [1.208, 1.217] (10) | 0.905 [0.902, 0.908] (10) | -0.838 [-0.848, -0.827] (10) | -0.051 [-0.061, -0.042] (10) | — (0) | — (0) | 0.066 [0.059, 0.074] (10) | not measurable |
| mean=1.34 | n28 | 10 | 0.238 [0.226, 0.249] (10) | 1.261 [1.258, 1.264] (10) | 0.941 [0.939, 0.943] (10) | -0.278 [-0.287, -0.270] (10) | -0.026 [-0.042, -0.009] (10) | — (0) | — (0) | -0.078 [-0.081, -0.075] (10) | not measurable |
| mean=1.34 | n46 | 10 | 0.365 [0.350, 0.380] (10) | 1.255 [1.248, 1.261] (10) | 0.936 [0.931, 0.941] (10) | -0.422 [-0.434, -0.411] (10) | -0.016 [-0.023, -0.008] (10) | — (0) | — (0) | -0.075 [-0.082, -0.068] (10) | not measurable |
| mean=1.34 | n64 | 10 | 0.528 [0.518, 0.538] (10) | 1.244 [1.240, 1.248] (10) | 0.928 [0.926, 0.931] (10) | -0.574 [-0.578, -0.570] (10) | -0.044 [-0.052, -0.037] (10) | — (0) | — (0) | -0.045 [-0.050, -0.040] (10) | not measurable |
| mean=1.34 | n82 | 10 | 0.690 [0.675, 0.706] (10) | 1.223 [1.219, 1.227] (10) | 0.913 [0.910, 0.916] (10) | -0.714 [-0.736, -0.692] (10) | -0.032 [-0.041, -0.022] (10) | — (0) | — (0) | 0.003 [-0.007, 0.012] (10) | not measurable |
| mean=1.55 | n10 | 10 | 0.071 [0.068, 0.074] (10) | 1.480 [1.477, 1.484] (10) | 0.955 [0.953, 0.957] (10) | -0.121 [-0.122, -0.119] (10) | -0.001 [-0.005, 0.002] (10) | — (0) | — (0) | 0.140 [0.137, 0.144] (10) | not measurable |
| mean=1.55 | n100 | 10 | 0.640 [0.629, 0.651] (10) | 1.415 [1.410, 1.419] (10) | 0.913 [0.910, 0.915] (10) | -0.926 [-0.933, -0.918] (10) | -0.058 [-0.071, -0.046] (10) | — (0) | — (0) | 0.171 [0.165, 0.177] (10) | not measurable |
| mean=1.55 | n28 | 10 | 0.181 [0.171, 0.191] (10) | 1.468 [1.463, 1.472] (10) | 0.947 [0.944, 0.950] (10) | -0.294 [-0.306, -0.282] (10) | -0.030 [-0.049, -0.011] (10) | — (0) | — (0) | 0.128 [0.123, 0.132] (10) | not measurable |
| mean=1.55 | n46 | 10 | 0.277 [0.265, 0.289] (10) | 1.455 [1.448, 1.462] (10) | 0.939 [0.934, 0.943] (10) | -0.440 [-0.452, -0.428] (10) | -0.023 [-0.038, -0.008] (10) | — (0) | — (0) | 0.117 [0.110, 0.124] (10) | not measurable |
| mean=1.55 | n64 | 10 | 0.402 [0.394, 0.411] (10) | 1.449 [1.445, 1.453] (10) | 0.935 [0.932, 0.937] (10) | -0.617 [-0.622, -0.611] (10) | -0.050 [-0.063, -0.037] (10) | — (0) | — (0) | 0.125 [0.120, 0.130] (10) | not measurable |
| mean=1.55 | n82 | 10 | 0.528 [0.515, 0.541] (10) | 1.424 [1.421, 1.428] (10) | 0.919 [0.917, 0.921] (10) | -0.782 [-0.799, -0.765] (10) | -0.034 [-0.050, -0.018] (10) | — (0) | — (0) | 0.135 [0.128, 0.143] (10) | not measurable |
| std=0.13 | n10 | 10 | 0.158 [0.143, 0.173] (10) | 0.606 [0.574, 0.638] (10) | 0.935 [0.923, 0.946] (10) | -0.002 [-0.010, 0.006] (10) | 0.013 [-0.024, 0.050] (10) | — (0) | — (0) | -0.734 [-0.766, -0.702] (10) | not measurable |
| std=0.13 | n100 | 10 | 1.419 [1.387, 1.452] (10) | 0.556 [0.537, 0.575] (10) | 0.863 [0.852, 0.874] (10) | -0.180 [-0.217, -0.144] (10) | -0.028 [-0.041, -0.014] (10) | -0.111 [-0.131, -0.092] (10) | -0.408 [-0.432, -0.384] (10) | -0.288 [-0.307, -0.269] (10) | not established on the experiment code |
| std=0.13 | n28 | 10 | 0.419 [0.405, 0.434] (10) | 0.597 [0.581, 0.613] (10) | 0.906 [0.887, 0.925] (10) | -0.027 [-0.063, 0.008] (10) | 0.006 [-0.013, 0.024] (10) | — (0) | — (0) | -0.722 [-0.740, -0.705] (10) | not measurable |
| std=0.13 | n46 | 10 | 0.668 [0.636, 0.699] (10) | 0.567 [0.552, 0.583] (10) | 0.874 [0.859, 0.890] (10) | -0.079 [-0.101, -0.057] (10) | -0.000 [-0.021, 0.021] (10) | — (0) | — (0) | -0.663 [-0.672, -0.655] (10) | not measurable |
| std=0.13 | n64 | 10 | 0.932 [0.907, 0.957] (10) | 0.561 [0.542, 0.580] (10) | 0.871 [0.861, 0.881] (10) | -0.087 [-0.131, -0.043] (10) | -0.010 [-0.019, -0.001] (10) | — (0) | — (0) | -0.534 [-0.551, -0.516] (10) | not measurable |
| std=0.13 | n82 | 10 | 1.204 [1.180, 1.228] (10) | 0.551 [0.540, 0.561] (10) | 0.855 [0.846, 0.863] (10) | -0.124 [-0.154, -0.093] (10) | -0.020 [-0.030, -0.011] (10) | -0.236 [-0.255, -0.218] (10) | -0.449 [-0.460, -0.439] (10) | -0.400 [-0.416, -0.383] (10) | not established on the experiment code |
| std=0.26 | n10 | 10 | 0.153 [0.124, 0.181] (10) | 0.595 [0.522, 0.669] (10) | 0.912 [0.885, 0.939] (10) | 0.014 [-0.006, 0.034] (10) | -0.012 [-0.086, 0.063] (10) | — (0) | — (0) | -0.745 [-0.818, -0.671] (10) | not measurable |
| std=0.26 | n100 | 10 | 1.424 [1.370, 1.479] (10) | 0.514 [0.478, 0.551] (10) | 0.818 [0.801, 0.835] (10) | -0.163 [-0.224, -0.102] (10) | -0.044 [-0.054, -0.034] (10) | -0.152 [-0.185, -0.119] (10) | -0.441 [-0.482, -0.399] (10) | -0.328 [-0.361, -0.294] (10) | not established on the experiment code |
| std=0.26 | n28 | 10 | 0.428 [0.410, 0.445] (10) | 0.571 [0.534, 0.609] (10) | 0.860 [0.826, 0.895] (10) | -0.025 [-0.076, 0.026] (10) | 0.003 [-0.024, 0.031] (10) | — (0) | — (0) | -0.746 [-0.787, -0.706] (10) | not measurable |
| std=0.26 | n46 | 10 | 0.670 [0.629, 0.710] (10) | 0.536 [0.497, 0.574] (10) | 0.845 [0.819, 0.872] (10) | -0.087 [-0.126, -0.047] (10) | -0.019 [-0.041, 0.003] (10) | — (0) | — (0) | -0.694 [-0.722, -0.665] (10) | not measurable |
| std=0.26 | n64 | 10 | 0.933 [0.888, 0.978] (10) | 0.523 [0.488, 0.557] (10) | 0.821 [0.801, 0.841] (10) | -0.115 [-0.173, -0.057] (10) | -0.028 [-0.043, -0.014] (10) | -0.403 [-0.875, 0.070] (2) | -0.478 [-1.024, 0.069] (2) | -0.571 [-0.606, -0.537] (10) | not measurable |
| std=0.26 | n82 | 10 | 1.198 [1.157, 1.239] (10) | 0.513 [0.488, 0.537] (10) | 0.815 [0.792, 0.838] (10) | -0.146 [-0.194, -0.098] (10) | -0.025 [-0.046, -0.005] (10) | -0.279 [-0.312, -0.245] (10) | -0.487 [-0.512, -0.463] (10) | -0.441 [-0.471, -0.410] (10) | not established on the experiment code |
| tau=0.25 | n10 | 10 | 0.164 [0.162, 0.166] (10) | 0.604 [0.603, 0.605] (10) | 0.929 [0.928, 0.931] (10) | -0.016 [-0.037, 0.004] (10) | 0.000 [-0.002, 0.003] (10) | — (0) | — (0) | -0.736 [-0.737, -0.735] (10) | not measurable |
| tau=0.25 | n100 | 10 | 1.481 [1.477, 1.484] (10) | 0.584 [0.583, 0.586] (10) | 0.899 [0.897, 0.901] (10) | -0.123 [-0.131, -0.114] (10) | -0.005 [-0.009, -0.001] (10) | -0.054 [-0.056, -0.052] (10) | -0.335 [-0.338, -0.332] (10) | -0.231 [-0.233, -0.229] (10) | not established on the experiment code |
| tau=0.25 | n28 | 10 | 0.420 [0.402, 0.438] (10) | 0.609 [0.606, 0.612] (10) | 0.937 [0.933, 0.941] (10) | -0.023 [-0.046, 0.001] (10) | 0.018 [0.014, 0.021] (10) | — (0) | — (0) | -0.711 [-0.716, -0.705] (10) | not measurable |
| tau=0.25 | n46 | 10 | 0.681 [0.663, 0.698] (10) | 0.604 [0.601, 0.607] (10) | 0.929 [0.925, 0.933] (10) | -0.052 [-0.065, -0.040] (10) | -0.011 [-0.015, -0.008] (10) | — (0) | — (0) | -0.621 [-0.628, -0.614] (10) | not measurable |
| tau=0.25 | n64 | 10 | 0.964 [0.961, 0.968] (10) | 0.588 [0.587, 0.589] (10) | 0.904 [0.903, 0.906] (10) | -0.059 [-0.065, -0.053] (10) | -0.007 [-0.010, -0.005] (10) | — (0) | — (0) | -0.490 [-0.492, -0.487] (10) | not measurable |
| tau=0.25 | n82 | 10 | 1.228 [1.209, 1.248] (10) | 0.585 [0.583, 0.586] (10) | 0.899 [0.897, 0.902] (10) | -0.085 [-0.106, -0.063] (10) | 0.003 [-0.002, 0.007] (10) | -0.187 [-0.199, -0.175] (10) | -0.415 [-0.417, -0.414] (10) | -0.353 [-0.364, -0.343] (10) | not established on the experiment code |
| tau=0.75 | n10 | 10 | 0.156 [0.153, 0.159] (10) | 0.605 [0.600, 0.610] (10) | 0.931 [0.924, 0.938] (10) | -0.013 [-0.015, -0.010] (10) | 0.068 [0.059, 0.077] (10) | — (0) | — (0) | -0.735 [-0.740, -0.730] (10) | not measurable |
| tau=0.75 | n100 | 10 | 1.412 [1.404, 1.420] (10) | 0.536 [0.531, 0.542] (10) | 0.825 [0.817, 0.834] (10) | -0.184 [-0.194, -0.174] (10) | -0.019 [-0.026, -0.013] (10) | -0.134 [-0.141, -0.128] (10) | -0.437 [-0.446, -0.429] (10) | -0.311 [-0.318, -0.304] (10) | not established on the experiment code |
| tau=0.75 | n28 | 10 | 0.411 [0.395, 0.427] (10) | 0.592 [0.587, 0.596] (10) | 0.910 [0.904, 0.917] (10) | -0.028 [-0.042, -0.015] (10) | -0.007 [-0.017, 0.003] (10) | — (0) | — (0) | -0.730 [-0.734, -0.725] (10) | not measurable |
| tau=0.75 | n46 | 10 | 0.664 [0.650, 0.678] (10) | 0.562 [0.554, 0.569] (10) | 0.864 [0.853, 0.875] (10) | -0.061 [-0.075, -0.046] (10) | -0.020 [-0.030, -0.011] (10) | — (0) | — (0) | -0.671 [-0.680, -0.663] (10) | not measurable |
| tau=0.75 | n64 | 10 | 0.931 [0.926, 0.936] (10) | 0.546 [0.538, 0.555] (10) | 0.841 [0.828, 0.853] (10) | -0.086 [-0.094, -0.078] (10) | -0.014 [-0.018, -0.010] (10) | — (0) | — (0) | -0.549 [-0.558, -0.540] (10) | not measurable |
| tau=0.75 | n82 | 10 | 1.176 [1.152, 1.200] (10) | 0.539 [0.533, 0.545] (10) | 0.830 [0.820, 0.839] (10) | -0.137 [-0.149, -0.125] (10) | -0.009 [-0.015, -0.003] (10) | -0.266 [-0.281, -0.251] (10) | -0.461 [-0.467, -0.455] (10) | -0.426 [-0.438, -0.414] (10) | not established on the experiment code |
| tau=1.0 | n10 | 10 | 0.155 [0.152, 0.157] (10) | 0.608 [0.604, 0.611] (10) | 0.935 [0.930, 0.940] (10) | -0.011 [-0.013, -0.008] (10) | 0.044 [0.035, 0.053] (10) | — (0) | — (0) | -0.732 [-0.736, -0.729] (10) | not measurable |
| tau=1.0 | n100 | 10 | 1.395 [1.385, 1.404] (10) | 0.521 [0.514, 0.527] (10) | 0.801 [0.791, 0.811] (10) | -0.184 [-0.199, -0.170] (10) | -0.030 [-0.036, -0.023] (10) | -0.159 [-0.165, -0.153] (10) | -0.467 [-0.475, -0.460] (10) | -0.335 [-0.341, -0.329] (10) | not established on the experiment code |
| tau=1.0 | n28 | 10 | 0.410 [0.393, 0.427] (10) | 0.578 [0.572, 0.583] (10) | 0.889 [0.880, 0.898] (10) | -0.024 [-0.038, -0.009] (10) | -0.007 [-0.016, 0.002] (10) | — (0) | — (0) | -0.744 [-0.749, -0.739] (10) | not measurable |
| tau=1.0 | n46 | 10 | 0.655 [0.641, 0.668] (10) | 0.548 [0.538, 0.558] (10) | 0.843 [0.827, 0.858] (10) | -0.062 [-0.079, -0.044] (10) | -0.013 [-0.026, -0.001] (10) | — (0) | — (0) | -0.689 [-0.700, -0.679] (10) | not measurable |
| tau=1.0 | n64 | 10 | 0.913 [0.904, 0.923] (10) | 0.538 [0.530, 0.545] (10) | 0.827 [0.816, 0.839] (10) | -0.105 [-0.115, -0.096] (10) | -0.021 [-0.025, -0.017] (10) | — (0) | — (0) | -0.567 [-0.578, -0.556] (10) | not measurable |
| tau=1.0 | n82 | 10 | 1.164 [1.145, 1.184] (10) | 0.523 [0.515, 0.531] (10) | 0.805 [0.792, 0.817] (10) | -0.132 [-0.156, -0.109] (10) | -0.018 [-0.026, -0.010] (10) | -0.289 [-0.302, -0.276] (10) | -0.477 [-0.485, -0.469] (10) | -0.448 [-0.458, -0.437] (10) | not established on the experiment code |
| social_factor=2.55 | n10 | 10 | 0.161 [0.158, 0.164] (10) | 0.592 [0.591, 0.592] (10) | 0.910 [0.909, 0.911] (10) | -0.025 [-0.037, -0.013] (10) | 0.040 [0.035, 0.045] (10) | — (0) | — (0) | -0.748 [-0.749, -0.748] (10) | not measurable |
| social_factor=2.55 | n100 | 10 | 1.468 [1.462, 1.474] (10) | 0.575 [0.573, 0.578] (10) | 0.885 [0.881, 0.889] (10) | -0.136 [-0.147, -0.125] (10) | -0.012 [-0.014, -0.009] (10) | -0.069 [-0.072, -0.066] (10) | -0.354 [-0.358, -0.350] (10) | -0.246 [-0.249, -0.243] (10) | not established on the experiment code |
| social_factor=2.55 | n28 | 10 | 0.419 [0.402, 0.436] (10) | 0.612 [0.609, 0.615] (10) | 0.942 [0.937, 0.946] (10) | -0.018 [-0.039, 0.002] (10) | 0.006 [0.001, 0.010] (10) | — (0) | — (0) | -0.708 [-0.713, -0.702] (10) | not measurable |
| social_factor=2.55 | n46 | 10 | 0.680 [0.663, 0.696] (10) | 0.600 [0.598, 0.603] (10) | 0.924 [0.920, 0.927] (10) | -0.047 [-0.060, -0.035] (10) | -0.014 [-0.021, -0.008] (10) | — (0) | — (0) | -0.625 [-0.633, -0.617] (10) | not measurable |
| social_factor=2.55 | n64 | 10 | 0.952 [0.948, 0.957] (10) | 0.595 [0.592, 0.597] (10) | 0.915 [0.911, 0.919] (10) | -0.072 [-0.077, -0.066] (10) | -0.018 [-0.025, -0.011] (10) | — (0) | — (0) | -0.489 [-0.492, -0.487] (10) | not measurable |
| social_factor=2.55 | n82 | 10 | 1.220 [1.199, 1.242] (10) | 0.584 [0.582, 0.586] (10) | 0.898 [0.895, 0.901] (10) | -0.103 [-0.119, -0.087] (10) | -0.006 [-0.010, -0.003] (10) | -0.193 [-0.205, -0.180] (10) | -0.416 [-0.418, -0.414] (10) | -0.358 [-0.369, -0.348] (10) | not established on the experiment code |
| social_factor=7.65 | n10 | 10 | 0.159 [0.157, 0.161] (10) | 0.588 [0.585, 0.590] (10) | 0.904 [0.900, 0.908] (10) | -0.020 [-0.025, -0.014] (10) | 0.058 [0.049, 0.067] (10) | — (0) | — (0) | -0.752 [-0.755, -0.750] (10) | not measurable |
| social_factor=7.65 | n100 | 10 | 1.425 [1.418, 1.433] (10) | 0.543 [0.542, 0.545] (10) | 0.836 [0.833, 0.838] (10) | -0.162 [-0.173, -0.152] (10) | -0.011 [-0.014, -0.007] (10) | -0.121 [-0.124, -0.118] (10) | -0.420 [-0.425, -0.414] (10) | -0.298 [-0.301, -0.295] (10) | not established on the experiment code |
| social_factor=7.65 | n28 | 10 | 0.410 [0.391, 0.429] (10) | 0.592 [0.587, 0.598] (10) | 0.911 [0.903, 0.920] (10) | -0.029 [-0.047, -0.012] (10) | -0.004 [-0.015, 0.006] (10) | — (0) | — (0) | -0.729 [-0.735, -0.724] (10) | not measurable |
| social_factor=7.65 | n46 | 10 | 0.663 [0.647, 0.679] (10) | 0.572 [0.569, 0.576] (10) | 0.880 [0.875, 0.886] (10) | -0.068 [-0.081, -0.055] (10) | -0.009 [-0.015, -0.003] (10) | — (0) | — (0) | -0.661 [-0.669, -0.653] (10) | not measurable |
| social_factor=7.65 | n64 | 10 | 0.935 [0.931, 0.939] (10) | 0.557 [0.553, 0.561] (10) | 0.857 [0.851, 0.864] (10) | -0.095 [-0.102, -0.087] (10) | -0.008 [-0.014, -0.002] (10) | — (0) | — (0) | -0.536 [-0.540, -0.531] (10) | not measurable |
| social_factor=7.65 | n82 | 10 | 1.193 [1.171, 1.214] (10) | 0.548 [0.546, 0.550] (10) | 0.843 [0.840, 0.846] (10) | -0.123 [-0.144, -0.103] (10) | -0.008 [-0.013, -0.003] (10) | -0.246 [-0.260, -0.232] (10) | -0.452 [-0.454, -0.450] (10) | -0.408 [-0.419, -0.397] (10) | not established on the experiment code |
| social_factor=10.2 | n10 | 10 | 0.159 [0.157, 0.161] (10) | 0.588 [0.585, 0.591] (10) | 0.905 [0.899, 0.910] (10) | -0.017 [-0.022, -0.013] (10) | 0.057 [0.048, 0.066] (10) | — (0) | — (0) | -0.752 [-0.755, -0.749] (10) | not measurable |
| social_factor=10.2 | n100 | 10 | 1.414 [1.408, 1.421] (10) | 0.513 [0.510, 0.516] (10) | 0.789 [0.784, 0.793] (10) | -0.168 [-0.177, -0.159] (10) | -0.027 [-0.033, -0.021] (10) | -0.157 [-0.161, -0.153] (10) | -0.459 [-0.465, -0.454] (10) | -0.334 [-0.337, -0.330] (10) | not established on the experiment code |
| social_factor=10.2 | n28 | 10 | 0.405 [0.388, 0.422] (10) | 0.575 [0.568, 0.582] (10) | 0.885 [0.874, 0.896] (10) | -0.036 [-0.051, -0.021] (10) | -0.013 [-0.023, -0.002] (10) | — (0) | — (0) | -0.747 [-0.755, -0.740] (10) | not measurable |
| social_factor=10.2 | n46 | 10 | 0.658 [0.642, 0.673] (10) | 0.558 [0.554, 0.563] (10) | 0.859 [0.852, 0.866] (10) | -0.071 [-0.084, -0.059] (10) | -0.022 [-0.028, -0.016] (10) | — (0) | — (0) | -0.677 [-0.686, -0.669] (10) | not measurable |
| social_factor=10.2 | n64 | 10 | 0.923 [0.919, 0.928] (10) | 0.543 [0.540, 0.547] (10) | 0.836 [0.830, 0.842] (10) | -0.093 [-0.105, -0.081] (10) | -0.011 [-0.017, -0.005] (10) | — (0) | — (0) | -0.556 [-0.560, -0.552] (10) | not measurable |
| social_factor=10.2 | n82 | 10 | 1.181 [1.164, 1.198] (10) | 0.527 [0.523, 0.532] (10) | 0.811 [0.805, 0.818] (10) | -0.132 [-0.144, -0.121] (10) | -0.012 [-0.019, -0.004] (10) | -0.274 [-0.284, -0.264] (10) | -0.473 [-0.477, -0.468] (10) | -0.435 [-0.443, -0.426] (10) | not established on the experiment code |
| gamma=0.2 | n10 | 10 | 0.162 [0.160, 0.165] (10) | 0.602 [0.602, 0.603] (10) | 0.927 [0.926, 0.927] (10) | -0.025 [-0.040, -0.009] (10) | 0.032 [0.029, 0.035] (10) | — (0) | — (0) | -0.738 [-0.738, -0.737] (10) | not measurable |
| gamma=0.2 | n100 | 10 | 1.509 [1.499, 1.518] (10) | 0.590 [0.587, 0.592] (10) | 0.907 [0.903, 0.911] (10) | -0.092 [-0.104, -0.079] (10) | -0.011 [-0.014, -0.007] (10) | -0.036 [-0.038, -0.034] (10) | -0.309 [-0.314, -0.305] (10) | -0.213 [-0.215, -0.211] (10) | not established on the experiment code |
| gamma=0.2 | n28 | 10 | 0.424 [0.405, 0.443] (10) | 0.621 [0.619, 0.623] (10) | 0.955 [0.952, 0.958] (10) | -0.008 [-0.031, 0.014] (10) | 0.016 [0.015, 0.017] (10) | — (0) | — (0) | -0.698 [-0.703, -0.693] (10) | not measurable |
| gamma=0.2 | n46 | 10 | 0.689 [0.673, 0.705] (10) | 0.617 [0.613, 0.620] (10) | 0.948 [0.944, 0.953] (10) | -0.039 [-0.056, -0.022] (10) | -0.011 [-0.015, -0.007] (10) | — (0) | — (0) | -0.605 [-0.614, -0.595] (10) | not measurable |
| gamma=0.2 | n64 | 10 | 0.974 [0.972, 0.977] (10) | 0.611 [0.610, 0.612] (10) | 0.940 [0.938, 0.941] (10) | -0.043 [-0.049, -0.037] (10) | -0.022 [-0.026, -0.019] (10) | — (0) | — (0) | -0.461 [-0.463, -0.460] (10) | not measurable |
| gamma=0.2 | n82 | 10 | 1.244 [1.225, 1.263] (10) | 0.598 [0.595, 0.601] (10) | 0.920 [0.915, 0.925] (10) | -0.070 [-0.088, -0.052] (10) | -0.012 [-0.017, -0.008] (10) | -0.164 [-0.176, -0.151] (10) | -0.402 [-0.405, -0.399] (10) | -0.332 [-0.342, -0.321] (10) | not established on the experiment code |
| gamma=0.5 | n10 | 10 | 0.158 [0.156, 0.160] (10) | 0.590 [0.586, 0.594] (10) | 0.908 [0.902, 0.914] (10) | -0.019 [-0.024, -0.014] (10) | 0.063 [0.053, 0.072] (10) | — (0) | — (0) | -0.750 [-0.754, -0.746] (10) | not measurable |
| gamma=0.5 | n100 | 10 | 1.403 [1.396, 1.410] (10) | 0.513 [0.511, 0.516] (10) | 0.790 [0.786, 0.794] (10) | -0.167 [-0.183, -0.152] (10) | -0.017 [-0.022, -0.013] (10) | -0.162 [-0.166, -0.158] (10) | -0.468 [-0.474, -0.462] (10) | -0.338 [-0.342, -0.334] (10) | not established on the experiment code |
| gamma=0.5 | n28 | 10 | 0.408 [0.390, 0.425] (10) | 0.580 [0.570, 0.590] (10) | 0.893 [0.878, 0.908] (10) | -0.037 [-0.049, -0.024] (10) | -0.009 [-0.017, -0.002] (10) | — (0) | — (0) | -0.742 [-0.750, -0.733] (10) | not measurable |
| gamma=0.5 | n46 | 10 | 0.657 [0.642, 0.672] (10) | 0.552 [0.546, 0.558] (10) | 0.849 [0.840, 0.859] (10) | -0.074 [-0.087, -0.060] (10) | -0.007 [-0.014, -0.000] (10) | — (0) | — (0) | -0.684 [-0.692, -0.676] (10) | not measurable |
| gamma=0.5 | n64 | 10 | 0.919 [0.913, 0.926] (10) | 0.536 [0.530, 0.543] (10) | 0.825 [0.815, 0.835] (10) | -0.093 [-0.103, -0.082] (10) | -0.009 [-0.014, -0.004] (10) | — (0) | — (0) | -0.566 [-0.573, -0.558] (10) | not measurable |
| gamma=0.5 | n82 | 10 | 1.167 [1.148, 1.186] (10) | 0.524 [0.519, 0.529] (10) | 0.806 [0.799, 0.814] (10) | -0.136 [-0.149, -0.123] (10) | -0.017 [-0.025, -0.009] (10) | -0.286 [-0.298, -0.275] (10) | -0.476 [-0.481, -0.471] (10) | -0.445 [-0.454, -0.436] (10) | not established on the experiment code |
| gamma=0.7 | n10 | 10 | 0.157 [0.155, 0.159] (10) | 0.602 [0.598, 0.606] (10) | 0.927 [0.921, 0.932] (10) | -0.029 [-0.039, -0.020] (10) | 0.044 [0.037, 0.051] (10) | — (0) | — (0) | -0.738 [-0.742, -0.734] (10) | not measurable |
| gamma=0.7 | n100 | 10 | 1.363 [1.354, 1.372] (10) | 0.443 [0.440, 0.447] (10) | 0.682 [0.677, 0.687] (10) | -0.154 [-0.164, -0.143] (10) | -0.010 [-0.017, -0.004] (10) | -0.252 [-0.255, -0.249] (10) | -0.556 [-0.559, -0.553] (10) | -0.427 [-0.430, -0.425] (10) | not established on the experiment code |
| gamma=0.7 | n28 | 10 | 0.402 [0.388, 0.415] (10) | 0.559 [0.551, 0.567] (10) | 0.860 [0.847, 0.873] (10) | -0.035 [-0.050, -0.020] (10) | -0.010 [-0.015, -0.006] (10) | — (0) | — (0) | -0.764 [-0.773, -0.756] (10) | not measurable |
| gamma=0.7 | n46 | 10 | 0.654 [0.640, 0.667] (10) | 0.517 [0.511, 0.523] (10) | 0.795 [0.787, 0.804] (10) | -0.072 [-0.087, -0.057] (10) | -0.015 [-0.022, -0.008] (10) | — (0) | — (0) | -0.720 [-0.727, -0.714] (10) | not measurable |
| gamma=0.7 | n64 | 10 | 0.904 [0.899, 0.909] (10) | 0.488 [0.486, 0.491] (10) | 0.751 [0.747, 0.755] (10) | -0.092 [-0.110, -0.073] (10) | -0.021 [-0.031, -0.012] (10) | — (0) | — (0) | -0.622 [-0.624, -0.620] (10) | not measurable |
| gamma=0.7 | n82 | 10 | 1.141 [1.128, 1.155] (10) | 0.465 [0.458, 0.473] (10) | 0.716 [0.704, 0.727] (10) | -0.126 [-0.138, -0.113] (10) | -0.014 [-0.021, -0.007] (10) | -0.362 [-0.373, -0.352] (10) | -0.535 [-0.542, -0.527] (10) | -0.517 [-0.526, -0.509] (10) | not established on the experiment code |
| radius=0.2 | n10 | 10 | 0.160 [0.157, 0.162] (10) | 0.588 [0.586, 0.589] (10) | 0.904 [0.901, 0.907] (10) | -0.022 [-0.031, -0.014] (10) | 0.052 [0.044, 0.060] (10) | — (0) | — (0) | -0.752 [-0.754, -0.751] (10) | not measurable |
| radius=0.2 | n100 | 10 | 1.440 [1.433, 1.447] (10) | 0.558 [0.554, 0.561] (10) | 0.858 [0.853, 0.863] (10) | -0.161 [-0.174, -0.148] (10) | -0.013 [-0.018, -0.008] (10) | -0.100 [-0.102, -0.097] (10) | -0.393 [-0.397, -0.390] (10) | -0.276 [-0.279, -0.274] (10) | not established on the experiment code |
| radius=0.2 | n28 | 10 | 0.414 [0.396, 0.431] (10) | 0.601 [0.597, 0.605] (10) | 0.924 [0.918, 0.930] (10) | -0.026 [-0.043, -0.009] (10) | -0.005 [-0.014, 0.003] (10) | — (0) | — (0) | -0.720 [-0.726, -0.715] (10) | not measurable |
| radius=0.2 | n46 | 10 | 0.671 [0.653, 0.688] (10) | 0.580 [0.575, 0.586] (10) | 0.893 [0.884, 0.901] (10) | -0.065 [-0.080, -0.049] (10) | -0.015 [-0.023, -0.007] (10) | — (0) | — (0) | -0.649 [-0.656, -0.643] (10) | not measurable |
| radius=0.2 | n64 | 10 | 0.943 [0.938, 0.949] (10) | 0.568 [0.565, 0.572] (10) | 0.874 [0.869, 0.880] (10) | -0.082 [-0.091, -0.073] (10) | -0.005 [-0.011, 0.002] (10) | — (0) | — (0) | -0.520 [-0.526, -0.515] (10) | not measurable |
| radius=0.2 | n82 | 10 | 1.197 [1.175, 1.220] (10) | 0.561 [0.556, 0.567] (10) | 0.864 [0.855, 0.872] (10) | -0.114 [-0.124, -0.104] (10) | -0.008 [-0.009, -0.006] (10) | -0.230 [-0.244, -0.215] (10) | -0.439 [-0.444, -0.433] (10) | -0.392 [-0.404, -0.380] (10) | not established on the experiment code |
| radius=0.25 | n10 | 10 | 0.160 [0.157, 0.162] (10) | 0.588 [0.586, 0.589] (10) | 0.904 [0.901, 0.907] (10) | -0.022 [-0.031, -0.014] (10) | 0.052 [0.044, 0.060] (10) | — (0) | — (0) | -0.752 [-0.754, -0.751] (10) | not measurable |
| radius=0.25 | n100 | 10 | 1.440 [1.433, 1.447] (10) | 0.558 [0.554, 0.561] (10) | 0.858 [0.853, 0.863] (10) | -0.161 [-0.174, -0.148] (10) | -0.013 [-0.018, -0.008] (10) | -0.100 [-0.102, -0.097] (10) | -0.393 [-0.397, -0.390] (10) | -0.276 [-0.279, -0.274] (10) | not established on the experiment code |
| radius=0.25 | n28 | 10 | 0.414 [0.396, 0.431] (10) | 0.601 [0.597, 0.605] (10) | 0.924 [0.918, 0.930] (10) | -0.026 [-0.043, -0.009] (10) | -0.005 [-0.014, 0.003] (10) | — (0) | — (0) | -0.720 [-0.726, -0.715] (10) | not measurable |
| radius=0.25 | n46 | 10 | 0.671 [0.653, 0.688] (10) | 0.580 [0.575, 0.586] (10) | 0.893 [0.884, 0.901] (10) | -0.065 [-0.080, -0.049] (10) | -0.015 [-0.023, -0.007] (10) | — (0) | — (0) | -0.649 [-0.656, -0.643] (10) | not measurable |
| radius=0.25 | n64 | 10 | 0.943 [0.938, 0.949] (10) | 0.568 [0.565, 0.572] (10) | 0.874 [0.869, 0.880] (10) | -0.082 [-0.091, -0.073] (10) | -0.005 [-0.011, 0.002] (10) | — (0) | — (0) | -0.520 [-0.526, -0.515] (10) | not measurable |
| radius=0.25 | n82 | 10 | 1.197 [1.175, 1.220] (10) | 0.561 [0.556, 0.567] (10) | 0.864 [0.855, 0.872] (10) | -0.114 [-0.124, -0.104] (10) | -0.008 [-0.009, -0.006] (10) | -0.230 [-0.244, -0.215] (10) | -0.439 [-0.444, -0.433] (10) | -0.392 [-0.404, -0.380] (10) | not established on the experiment code |
| radius=0.3 | n10 | 10 | 0.160 [0.157, 0.162] (10) | 0.588 [0.586, 0.589] (10) | 0.904 [0.901, 0.907] (10) | -0.022 [-0.031, -0.014] (10) | 0.052 [0.044, 0.060] (10) | — (0) | — (0) | -0.752 [-0.754, -0.751] (10) | not measurable |
| radius=0.3 | n100 | 10 | 1.440 [1.433, 1.447] (10) | 0.558 [0.554, 0.561] (10) | 0.858 [0.853, 0.863] (10) | -0.161 [-0.174, -0.148] (10) | -0.013 [-0.018, -0.008] (10) | -0.100 [-0.102, -0.097] (10) | -0.393 [-0.397, -0.390] (10) | -0.276 [-0.279, -0.274] (10) | not established on the experiment code |
| radius=0.3 | n28 | 10 | 0.414 [0.396, 0.431] (10) | 0.601 [0.597, 0.605] (10) | 0.924 [0.918, 0.930] (10) | -0.026 [-0.043, -0.009] (10) | -0.005 [-0.014, 0.003] (10) | — (0) | — (0) | -0.720 [-0.726, -0.715] (10) | not measurable |
| radius=0.3 | n46 | 10 | 0.671 [0.653, 0.688] (10) | 0.580 [0.575, 0.586] (10) | 0.893 [0.884, 0.901] (10) | -0.065 [-0.080, -0.049] (10) | -0.015 [-0.023, -0.007] (10) | — (0) | — (0) | -0.649 [-0.656, -0.643] (10) | not measurable |
| radius=0.3 | n64 | 10 | 0.943 [0.938, 0.949] (10) | 0.568 [0.565, 0.572] (10) | 0.874 [0.869, 0.880] (10) | -0.082 [-0.091, -0.073] (10) | -0.005 [-0.011, 0.002] (10) | — (0) | — (0) | -0.520 [-0.526, -0.515] (10) | not measurable |
| radius=0.3 | n82 | 10 | 1.197 [1.175, 1.220] (10) | 0.561 [0.556, 0.567] (10) | 0.864 [0.855, 0.872] (10) | -0.114 [-0.124, -0.104] (10) | -0.008 [-0.009, -0.006] (10) | -0.230 [-0.244, -0.215] (10) | -0.439 [-0.444, -0.433] (10) | -0.392 [-0.404, -0.380] (10) | not established on the experiment code |
| kernel=wrapped_v2 | n10 | 10 | 0.160 [0.158, 0.162] (10) | 0.587 [0.586, 0.589] (10) | 0.904 [0.901, 0.906] (10) | -0.022 [-0.031, -0.014] (10) | 0.052 [0.044, 0.060] (10) | — (0) | — (0) | -0.753 [-0.754, -0.751] (10) | not measurable |
| kernel=wrapped_v2 | n100 | 10 | 1.425 [1.418, 1.431] (10) | 0.511 [0.509, 0.514] (10) | 0.786 [0.782, 0.790] (10) | -0.138 [-0.156, -0.121] (10) | -0.017 [-0.019, -0.015] (10) | -0.154 [-0.156, -0.151] (10) | -0.452 [-0.457, -0.448] (10) | -0.330 [-0.333, -0.327] (10) | not established on the experiment code |
| kernel=wrapped_v2 | n28 | 10 | 0.415 [0.397, 0.432] (10) | 0.582 [0.578, 0.585] (10) | 0.895 [0.890, 0.901] (10) | -0.025 [-0.040, -0.010] (10) | -0.012 [-0.022, -0.003] (10) | — (0) | — (0) | -0.739 [-0.743, -0.734] (10) | not measurable |
| kernel=wrapped_v2 | n46 | 10 | 0.668 [0.655, 0.682] (10) | 0.559 [0.555, 0.563] (10) | 0.860 [0.854, 0.866] (10) | -0.056 [-0.071, -0.041] (10) | -0.014 [-0.021, -0.008] (10) | — (0) | — (0) | -0.672 [-0.679, -0.665] (10) | not measurable |
| kernel=wrapped_v2 | n64 | 10 | 0.935 [0.931, 0.939] (10) | 0.539 [0.535, 0.543] (10) | 0.829 [0.823, 0.835] (10) | -0.079 [-0.090, -0.068] (10) | -0.023 [-0.030, -0.017] (10) | — (0) | — (0) | -0.554 [-0.558, -0.550] (10) | not measurable |
| kernel=wrapped_v2 | n82 | 10 | 1.194 [1.178, 1.210] (10) | 0.521 [0.517, 0.526] (10) | 0.802 [0.795, 0.809] (10) | -0.116 [-0.135, -0.096] (10) | -0.016 [-0.023, -0.010] (10) | -0.272 [-0.283, -0.261] (10) | -0.479 [-0.483, -0.474] (10) | -0.434 [-0.444, -0.425] (10) | not established on the experiment code |
| angular_n=1 | n10 | 10 | 0.159 [0.157, 0.162] (10) | 0.590 [0.587, 0.592] (10) | 0.907 [0.903, 0.911] (10) | -0.021 [-0.028, -0.014] (10) | 0.058 [0.049, 0.066] (10) | — (0) | — (0) | -0.750 [-0.753, -0.748] (10) | not measurable |
| angular_n=1 | n100 | 10 | 1.430 [1.424, 1.436] (10) | 0.540 [0.537, 0.544] (10) | 0.831 [0.826, 0.837] (10) | -0.154 [-0.177, -0.131] (10) | -0.009 [-0.017, -0.002] (10) | -0.122 [-0.126, -0.118] (10) | -0.419 [-0.424, -0.413] (10) | -0.298 [-0.302, -0.294] (10) | not established on the experiment code |
| angular_n=1 | n28 | 10 | 0.413 [0.397, 0.430] (10) | 0.600 [0.597, 0.604] (10) | 0.924 [0.918, 0.930] (10) | -0.024 [-0.041, -0.008] (10) | -0.010 [-0.017, -0.002] (10) | — (0) | — (0) | -0.721 [-0.725, -0.716] (10) | not measurable |
| angular_n=1 | n46 | 10 | 0.674 [0.657, 0.691] (10) | 0.568 [0.562, 0.574] (10) | 0.873 [0.864, 0.883] (10) | -0.055 [-0.072, -0.038] (10) | -0.014 [-0.022, -0.005] (10) | — (0) | — (0) | -0.660 [-0.670, -0.650] (10) | not measurable |
| angular_n=1 | n64 | 10 | 0.942 [0.934, 0.949] (10) | 0.554 [0.545, 0.564] (10) | 0.853 [0.838, 0.868] (10) | -0.078 [-0.091, -0.065] (10) | -0.008 [-0.013, -0.002] (10) | — (0) | — (0) | -0.535 [-0.544, -0.527] (10) | not measurable |
| angular_n=1 | n82 | 10 | 1.190 [1.168, 1.213] (10) | 0.549 [0.541, 0.556] (10) | 0.844 [0.833, 0.855] (10) | -0.120 [-0.137, -0.104] (10) | -0.006 [-0.011, -0.002] (10) | -0.247 [-0.261, -0.233] (10) | -0.451 [-0.459, -0.444] (10) | -0.409 [-0.420, -0.397] (10) | not established on the experiment code |
| angular_n=4 | n10 | 10 | 0.161 [0.158, 0.163] (10) | 0.587 [0.586, 0.588] (10) | 0.903 [0.902, 0.904] (10) | -0.025 [-0.037, -0.013] (10) | 0.037 [0.031, 0.043] (10) | — (0) | — (0) | -0.753 [-0.754, -0.752] (10) | not measurable |
| angular_n=4 | n100 | 10 | 1.449 [1.443, 1.454] (10) | 0.573 [0.572, 0.574] (10) | 0.881 [0.880, 0.883] (10) | -0.158 [-0.169, -0.147] (10) | -0.009 [-0.012, -0.007] (10) | -0.080 [-0.083, -0.077] (10) | -0.371 [-0.376, -0.366] (10) | -0.257 [-0.260, -0.254] (10) | not established on the experiment code |
| angular_n=4 | n28 | 10 | 0.415 [0.398, 0.432] (10) | 0.603 [0.598, 0.607] (10) | 0.927 [0.921, 0.934] (10) | -0.026 [-0.045, -0.007] (10) | 0.012 [0.005, 0.020] (10) | — (0) | — (0) | -0.718 [-0.724, -0.712] (10) | not measurable |
| angular_n=4 | n46 | 10 | 0.674 [0.657, 0.690] (10) | 0.588 [0.584, 0.593] (10) | 0.905 [0.898, 0.912] (10) | -0.061 [-0.075, -0.048] (10) | -0.013 [-0.017, -0.008] (10) | — (0) | — (0) | -0.640 [-0.649, -0.631] (10) | not measurable |
| angular_n=4 | n64 | 10 | 0.944 [0.940, 0.948] (10) | 0.579 [0.574, 0.583] (10) | 0.890 [0.883, 0.897] (10) | -0.080 [-0.085, -0.075] (10) | -0.004 [-0.010, 0.002] (10) | — (0) | — (0) | -0.510 [-0.515, -0.504] (10) | not measurable |
| angular_n=4 | n82 | 10 | 1.204 [1.186, 1.222] (10) | 0.571 [0.567, 0.574] (10) | 0.878 [0.873, 0.884] (10) | -0.113 [-0.132, -0.094] (10) | -0.006 [-0.011, -0.002] (10) | -0.216 [-0.228, -0.204] (10) | -0.429 [-0.433, -0.426] (10) | -0.379 [-0.390, -0.369] (10) | not established on the experiment code |
| relative_velocity_weight=1.0 | n10 | 10 | 0.161 [0.158, 0.163] (10) | 0.576 [0.575, 0.578] (10) | 0.887 [0.885, 0.889] (10) | -0.025 [-0.035, -0.015] (10) | 0.059 [0.050, 0.067] (10) | — (0) | — (0) | -0.764 [-0.765, -0.762] (10) | not measurable |
| relative_velocity_weight=1.0 | n100 | 10 | 1.474 [1.461, 1.487] (10) | 0.511 [0.504, 0.518] (10) | 0.786 [0.775, 0.797] (10) | -0.117 [-0.134, -0.099] (10) | -0.017 [-0.024, -0.009] (10) | -0.131 [-0.136, -0.126] (10) | -0.414 [-0.422, -0.407] (10) | -0.308 [-0.313, -0.303] (10) | not established on the experiment code |
| relative_velocity_weight=1.0 | n28 | 10 | 0.420 [0.402, 0.438] (10) | 0.585 [0.581, 0.588] (10) | 0.900 [0.894, 0.905] (10) | -0.015 [-0.031, 0.001] (10) | -0.006 [-0.012, -0.000] (10) | — (0) | — (0) | -0.735 [-0.739, -0.730] (10) | not measurable |
| relative_velocity_weight=1.0 | n46 | 10 | 0.685 [0.668, 0.702] (10) | 0.549 [0.543, 0.554] (10) | 0.844 [0.836, 0.852] (10) | -0.043 [-0.057, -0.028] (10) | -0.006 [-0.011, -0.001] (10) | — (0) | — (0) | -0.674 [-0.681, -0.667] (10) | not measurable |
| relative_velocity_weight=1.0 | n64 | 10 | 0.954 [0.949, 0.959] (10) | 0.533 [0.529, 0.538] (10) | 0.820 [0.814, 0.827] (10) | -0.064 [-0.074, -0.055] (10) | -0.020 [-0.025, -0.014] (10) | — (0) | — (0) | -0.550 [-0.555, -0.545] (10) | not measurable |
| relative_velocity_weight=1.0 | n82 | 10 | 1.225 [1.208, 1.242] (10) | 0.517 [0.511, 0.523] (10) | 0.795 [0.786, 0.805] (10) | -0.080 [-0.086, -0.074] (10) | -0.019 [-0.027, -0.011] (10) | -0.257 [-0.268, -0.246] (10) | -0.483 [-0.489, -0.477] (10) | -0.423 [-0.432, -0.413] (10) | not established on the experiment code |
| wall_factor=5.0 | n10 | 10 | 0.163 [0.160, 0.165] (10) | 0.593 [0.592, 0.594] (10) | 0.913 [0.911, 0.915] (10) | -0.021 [-0.039, -0.003] (10) | 0.013 [0.010, 0.016] (10) | — (0) | — (0) | -0.747 [-0.748, -0.746] (10) | not measurable |
| wall_factor=5.0 | n100 | 10 | 1.452 [1.446, 1.459] (10) | 0.564 [0.561, 0.568] (10) | 0.868 [0.863, 0.874] (10) | -0.156 [-0.175, -0.137] (10) | -0.013 [-0.020, -0.006] (10) | -0.087 [-0.092, -0.082] (10) | -0.377 [-0.383, -0.371] (10) | -0.264 [-0.269, -0.259] (10) | not established on the experiment code |
| wall_factor=5.0 | n28 | 10 | 0.418 [0.399, 0.437] (10) | 0.592 [0.588, 0.596] (10) | 0.911 [0.905, 0.918] (10) | -0.022 [-0.042, -0.001] (10) | 0.004 [-0.002, 0.009] (10) | — (0) | — (0) | -0.728 [-0.733, -0.722] (10) | not measurable |
| wall_factor=5.0 | n46 | 10 | 0.671 [0.655, 0.687] (10) | 0.588 [0.584, 0.591] (10) | 0.904 [0.898, 0.910] (10) | -0.058 [-0.071, -0.045] (10) | -0.017 [-0.024, -0.010] (10) | — (0) | — (0) | -0.642 [-0.650, -0.634] (10) | not measurable |
| wall_factor=5.0 | n64 | 10 | 0.949 [0.944, 0.955] (10) | 0.574 [0.569, 0.579] (10) | 0.883 [0.875, 0.890] (10) | -0.079 [-0.088, -0.071] (10) | -0.010 [-0.015, -0.005] (10) | — (0) | — (0) | -0.512 [-0.516, -0.507] (10) | not measurable |
| wall_factor=5.0 | n82 | 10 | 1.216 [1.198, 1.234] (10) | 0.562 [0.557, 0.567] (10) | 0.864 [0.857, 0.872] (10) | -0.100 [-0.115, -0.085] (10) | -0.006 [-0.011, -0.001] (10) | -0.217 [-0.229, -0.206] (10) | -0.438 [-0.443, -0.433] (10) | -0.382 [-0.392, -0.372] (10) | not established on the experiment code |
| wall_factor=20.0 | n10 | 10 | 0.155 [0.152, 0.159] (10) | 0.610 [0.606, 0.613] (10) | 0.938 [0.932, 0.944] (10) | -0.015 [-0.019, -0.011] (10) | 0.051 [0.043, 0.060] (10) | — (0) | — (0) | -0.730 [-0.734, -0.727] (10) | not measurable |
| wall_factor=20.0 | n100 | 10 | 1.431 [1.422, 1.440] (10) | 0.549 [0.547, 0.551] (10) | 0.845 [0.841, 0.848] (10) | -0.153 [-0.167, -0.140] (10) | -0.017 [-0.022, -0.012] (10) | -0.113 [-0.116, -0.109] (10) | -0.410 [-0.416, -0.403] (10) | -0.289 [-0.293, -0.286] (10) | not established on the experiment code |
| wall_factor=20.0 | n28 | 10 | 0.414 [0.397, 0.432] (10) | 0.612 [0.609, 0.615] (10) | 0.941 [0.937, 0.946] (10) | -0.022 [-0.037, -0.008] (10) | 0.006 [-0.002, 0.014] (10) | — (0) | — (0) | -0.709 [-0.712, -0.705] (10) | not measurable |
| wall_factor=20.0 | n46 | 10 | 0.675 [0.660, 0.691] (10) | 0.573 [0.568, 0.577] (10) | 0.881 [0.874, 0.888] (10) | -0.053 [-0.069, -0.037] (10) | -0.008 [-0.014, -0.002] (10) | — (0) | — (0) | -0.655 [-0.661, -0.649] (10) | not measurable |
| wall_factor=20.0 | n64 | 10 | 0.935 [0.926, 0.944] (10) | 0.570 [0.568, 0.573] (10) | 0.878 [0.874, 0.881] (10) | -0.082 [-0.094, -0.070] (10) | -0.015 [-0.020, -0.010] (10) | — (0) | — (0) | -0.523 [-0.527, -0.519] (10) | not measurable |
| wall_factor=20.0 | n82 | 10 | 1.192 [1.174, 1.210] (10) | 0.556 [0.553, 0.559] (10) | 0.855 [0.851, 0.859] (10) | -0.119 [-0.133, -0.106] (10) | -0.011 [-0.018, -0.004] (10) | -0.238 [-0.250, -0.227] (10) | -0.444 [-0.447, -0.441] (10) | -0.401 [-0.410, -0.391] (10) | not established on the experiment code |
| wall_law=surface_distance_unit_normal_v2 | n10 | 10 | 0.157 [0.154, 0.160] (10) | 0.602 [0.599, 0.605] (10) | 0.926 [0.921, 0.931] (10) | -0.016 [-0.020, -0.012] (10) | 0.058 [0.048, 0.067] (10) | — (0) | — (0) | -0.738 [-0.741, -0.735] (10) | not measurable |
| wall_law=surface_distance_unit_normal_v2 | n100 | 10 | 1.431 [1.423, 1.439] (10) | 0.556 [0.552, 0.559] (10) | 0.855 [0.849, 0.860] (10) | -0.158 [-0.169, -0.147] (10) | -0.016 [-0.021, -0.010] (10) | -0.106 [-0.111, -0.101] (10) | -0.403 [-0.410, -0.396] (10) | -0.283 [-0.287, -0.278] (10) | not established on the experiment code |
| wall_law=surface_distance_unit_normal_v2 | n28 | 10 | 0.415 [0.397, 0.433] (10) | 0.606 [0.604, 0.609] (10) | 0.933 [0.929, 0.937] (10) | -0.022 [-0.037, -0.007] (10) | -0.005 [-0.011, 0.001] (10) | — (0) | — (0) | -0.714 [-0.718, -0.710] (10) | not measurable |
| wall_law=surface_distance_unit_normal_v2 | n46 | 10 | 0.671 [0.653, 0.689] (10) | 0.577 [0.570, 0.583] (10) | 0.887 [0.877, 0.898] (10) | -0.058 [-0.069, -0.047] (10) | -0.010 [-0.013, -0.007] (10) | — (0) | — (0) | -0.653 [-0.660, -0.646] (10) | not measurable |
| wall_law=surface_distance_unit_normal_v2 | n64 | 10 | 0.940 [0.933, 0.948] (10) | 0.570 [0.566, 0.574] (10) | 0.877 [0.871, 0.883] (10) | -0.081 [-0.090, -0.073] (10) | -0.017 [-0.024, -0.010] (10) | — (0) | — (0) | -0.520 [-0.524, -0.517] (10) | not measurable |
| wall_law=surface_distance_unit_normal_v2 | n82 | 10 | 1.199 [1.179, 1.218] (10) | 0.560 [0.557, 0.564] (10) | 0.862 [0.857, 0.868] (10) | -0.114 [-0.127, -0.100] (10) | -0.011 [-0.017, -0.004] (10) | -0.229 [-0.241, -0.218] (10) | -0.440 [-0.443, -0.436] (10) | -0.392 [-0.402, -0.383] (10) | not established on the experiment code |
| wall_law=body_edge_exponential_v3 | n10 | 10 | 0.165 [0.160, 0.170] (10) | 0.650 [0.650, 0.650] (10) | 1.000 [1.000, 1.000] (10) | 0.011 [-0.002, 0.023] (10) | 0.000 [0.000, 0.000] (10) | — (0) | — (0) | -0.690 [-0.690, -0.690] (10) | not measurable |
| wall_law=body_edge_exponential_v3 | n100 | 10 | 1.472 [1.465, 1.479] (10) | 0.575 [0.573, 0.577] (10) | 0.884 [0.881, 0.887] (10) | -0.131 [-0.141, -0.121] (10) | -0.008 [-0.010, -0.006] (10) | -0.068 [-0.071, -0.065] (10) | -0.352 [-0.356, -0.347] (10) | -0.245 [-0.248, -0.242] (10) | not established on the experiment code |
| wall_law=body_edge_exponential_v3 | n28 | 10 | 0.425 [0.408, 0.443] (10) | 0.634 [0.633, 0.636] (10) | 0.976 [0.973, 0.978] (10) | -0.013 [-0.037, 0.011] (10) | -0.004 [-0.006, -0.001] (10) | — (0) | — (0) | -0.684 [-0.688, -0.681] (10) | not measurable |
| wall_law=body_edge_exponential_v3 | n46 | 10 | 0.684 [0.667, 0.701] (10) | 0.610 [0.606, 0.614] (10) | 0.938 [0.933, 0.944] (10) | -0.042 [-0.056, -0.028] (10) | -0.022 [-0.024, -0.020] (10) | — (0) | — (0) | -0.613 [-0.621, -0.606] (10) | not measurable |
| wall_law=body_edge_exponential_v3 | n64 | 10 | 0.957 [0.952, 0.962] (10) | 0.590 [0.586, 0.595] (10) | 0.908 [0.901, 0.915] (10) | -0.058 [-0.070, -0.045] (10) | -0.008 [-0.013, -0.003] (10) | — (0) | — (0) | -0.491 [-0.496, -0.486] (10) | not measurable |
| wall_law=body_edge_exponential_v3 | n82 | 10 | 1.225 [1.203, 1.246] (10) | 0.578 [0.575, 0.581] (10) | 0.889 [0.884, 0.895] (10) | -0.096 [-0.106, -0.086] (10) | -0.007 [-0.014, 0.000] (10) | -0.196 [-0.209, -0.183] (10) | -0.422 [-0.425, -0.419] (10) | -0.361 [-0.372, -0.351] (10) | not established on the experiment code |
| dt=0.05 | n10 | 10 | 0.160 [0.158, 0.162] (10) | 0.587 [0.586, 0.589] (10) | 0.904 [0.901, 0.907] (10) | -0.022 [-0.031, -0.014] (10) | 0.052 [0.044, 0.060] (10) | — (0) | — (0) | -0.753 [-0.754, -0.751] (10) | not measurable |
| dt=0.05 | n100 | 10 | 1.447 [1.440, 1.453] (10) | 0.555 [0.552, 0.558] (10) | 0.853 [0.849, 0.858] (10) | -0.150 [-0.165, -0.136] (10) | -0.016 [-0.020, -0.012] (10) | -0.099 [-0.103, -0.096] (10) | -0.391 [-0.396, -0.386] (10) | -0.276 [-0.280, -0.273] (10) | not established on the experiment code |
| dt=0.05 | n28 | 10 | 0.414 [0.396, 0.431] (10) | 0.600 [0.596, 0.604] (10) | 0.923 [0.917, 0.930] (10) | -0.026 [-0.044, -0.008] (10) | -0.005 [-0.013, 0.002] (10) | — (0) | — (0) | -0.721 [-0.727, -0.715] (10) | not measurable |
| dt=0.05 | n46 | 10 | 0.672 [0.656, 0.688] (10) | 0.577 [0.572, 0.582] (10) | 0.888 [0.880, 0.895] (10) | -0.062 [-0.074, -0.049] (10) | -0.013 [-0.021, -0.004] (10) | — (0) | — (0) | -0.652 [-0.660, -0.645] (10) | not measurable |
| dt=0.05 | n64 | 10 | 0.947 [0.941, 0.953] (10) | 0.572 [0.569, 0.575] (10) | 0.880 [0.875, 0.885] (10) | -0.082 [-0.091, -0.072] (10) | -0.010 [-0.015, -0.005] (10) | — (0) | — (0) | -0.515 [-0.517, -0.513] (10) | not measurable |
| dt=0.05 | n82 | 10 | 1.200 [1.175, 1.225] (10) | 0.563 [0.560, 0.567] (10) | 0.867 [0.862, 0.872] (10) | -0.113 [-0.135, -0.091] (10) | -0.012 [-0.019, -0.006] (10) | -0.226 [-0.242, -0.210] (10) | -0.437 [-0.440, -0.433] (10) | -0.389 [-0.402, -0.376] (10) | not established on the experiment code |
| dt=0.025 | n10 | 10 | 0.160 [0.158, 0.162] (10) | 0.587 [0.585, 0.589] (10) | 0.904 [0.901, 0.906] (10) | -0.023 [-0.031, -0.014] (10) | 0.053 [0.044, 0.061] (10) | — (0) | — (0) | -0.753 [-0.755, -0.751] (10) | not measurable |
| dt=0.025 | n100 | 10 | 1.453 [1.444, 1.462] (10) | 0.554 [0.550, 0.558] (10) | 0.853 [0.847, 0.858] (10) | -0.151 [-0.168, -0.134] (10) | -0.017 [-0.022, -0.012] (10) | -0.097 [-0.100, -0.094] (10) | -0.387 [-0.392, -0.382] (10) | -0.274 [-0.277, -0.271] (10) | not established on the experiment code |
| dt=0.025 | n28 | 10 | 0.414 [0.396, 0.431] (10) | 0.600 [0.596, 0.604] (10) | 0.923 [0.916, 0.929] (10) | -0.026 [-0.044, -0.007] (10) | -0.006 [-0.013, 0.001] (10) | — (0) | — (0) | -0.721 [-0.727, -0.715] (10) | not measurable |
| dt=0.025 | n46 | 10 | 0.671 [0.654, 0.688] (10) | 0.578 [0.573, 0.582] (10) | 0.889 [0.882, 0.895] (10) | -0.062 [-0.075, -0.048] (10) | -0.014 [-0.021, -0.008] (10) | — (0) | — (0) | -0.652 [-0.660, -0.644] (10) | not measurable |
| dt=0.025 | n64 | 10 | 0.949 [0.945, 0.953] (10) | 0.570 [0.568, 0.573] (10) | 0.877 [0.873, 0.881] (10) | -0.080 [-0.088, -0.072] (10) | -0.015 [-0.019, -0.011] (10) | — (0) | — (0) | -0.515 [-0.519, -0.512] (10) | not measurable |
| dt=0.025 | n82 | 10 | 1.200 [1.177, 1.222] (10) | 0.558 [0.554, 0.562] (10) | 0.859 [0.853, 0.865] (10) | -0.115 [-0.134, -0.095] (10) | -0.014 [-0.022, -0.006] (10) | -0.231 [-0.247, -0.215] (10) | -0.442 [-0.446, -0.438] (10) | -0.394 [-0.408, -0.381] (10) | not established on the experiment code |
| cap_multiplier=1.3 | n10 | 10 | 0.158 [0.156, 0.160] (10) | 0.649 [0.647, 0.652] (10) | 0.999 [0.995, 1.003] (10) | -0.009 [-0.014, -0.005] (10) | 0.003 [-0.000, 0.006] (10) | — (0) | — (0) | -0.691 [-0.693, -0.688] (10) | not measurable |
| cap_multiplier=1.3 | n100 | 10 | 1.300 [1.293, 1.307] (10) | 0.672 [0.668, 0.675] (10) | 1.033 [1.027, 1.039] (10) | -0.284 [-0.293, -0.275] (10) | -0.045 [-0.053, -0.037] (10) | -0.058 [-0.064, -0.052] (10) | -0.328 [-0.332, -0.325] (10) | -0.230 [-0.235, -0.225] (10) | not established on the experiment code |
| cap_multiplier=1.3 | n28 | 10 | 0.391 [0.375, 0.408] (10) | 0.669 [0.660, 0.678] (10) | 1.029 [1.015, 1.043] (10) | -0.054 [-0.072, -0.036] (10) | -0.013 [-0.028, 0.001] (10) | — (0) | — (0) | -0.657 [-0.664, -0.649] (10) | not measurable |
| cap_multiplier=1.3 | n46 | 10 | 0.611 [0.596, 0.626] (10) | 0.669 [0.664, 0.673] (10) | 1.029 [1.021, 1.036] (10) | -0.111 [-0.124, -0.098] (10) | -0.009 [-0.018, -0.001] (10) | — (0) | — (0) | -0.588 [-0.595, -0.580] (10) | not measurable |
| cap_multiplier=1.3 | n64 | 10 | 0.849 [0.842, 0.855] (10) | 0.674 [0.670, 0.678] (10) | 1.037 [1.031, 1.043] (10) | -0.168 [-0.177, -0.159] (10) | -0.037 [-0.044, -0.030] (10) | — (0) | — (0) | -0.465 [-0.471, -0.460] (10) | not measurable |
| cap_multiplier=1.3 | n82 | 10 | 1.087 [1.065, 1.108] (10) | 0.671 [0.664, 0.677] (10) | 1.032 [1.022, 1.041] (10) | -0.217 [-0.231, -0.202] (10) | -0.039 [-0.048, -0.030] (10) | -0.196 [-0.211, -0.182] (10) | -0.329 [-0.336, -0.323] (10) | -0.341 [-0.352, -0.330] (10) | not established on the experiment code |
| cap_multiplier=1.6 | n10 | 10 | 0.157 [0.154, 0.159] (10) | 0.649 [0.646, 0.652] (10) | 0.999 [0.994, 1.003] (10) | -0.008 [-0.013, -0.003] (10) | 0.009 [0.007, 0.012] (10) | — (0) | — (0) | -0.691 [-0.694, -0.688] (10) | not measurable |
| cap_multiplier=1.6 | n100 | 10 | 1.221 [1.210, 1.232] (10) | 0.707 [0.701, 0.713] (10) | 1.088 [1.079, 1.097] (10) | -0.298 [-0.313, -0.283] (10) | -0.070 [-0.081, -0.060] (10) | -0.069 [-0.077, -0.060] (10) | -0.293 [-0.299, -0.287] (10) | -0.234 [-0.242, -0.227] (10) | not established on the experiment code |
| cap_multiplier=1.6 | n28 | 10 | 0.391 [0.378, 0.404] (10) | 0.667 [0.659, 0.676] (10) | 1.027 [1.014, 1.040] (10) | -0.054 [-0.073, -0.035] (10) | -0.003 [-0.015, 0.008] (10) | — (0) | — (0) | -0.658 [-0.667, -0.649] (10) | not measurable |
| cap_multiplier=1.6 | n46 | 10 | 0.600 [0.587, 0.614] (10) | 0.669 [0.666, 0.673] (10) | 1.030 [1.025, 1.035] (10) | -0.112 [-0.126, -0.098] (10) | -0.010 [-0.020, -0.001] (10) | — (0) | — (0) | -0.591 [-0.598, -0.585] (10) | not measurable |
| cap_multiplier=1.6 | n64 | 10 | 0.823 [0.814, 0.832] (10) | 0.693 [0.689, 0.698] (10) | 1.067 [1.060, 1.074] (10) | -0.165 [-0.177, -0.154] (10) | -0.037 [-0.044, -0.029] (10) | — (0) | — (0) | -0.460 [-0.466, -0.454] (10) | not measurable |
| cap_multiplier=1.6 | n82 | 10 | 1.032 [1.015, 1.048] (10) | 0.700 [0.694, 0.706] (10) | 1.077 [1.067, 1.087] (10) | -0.236 [-0.252, -0.220] (10) | -0.052 [-0.067, -0.038] (10) | -0.206 [-0.221, -0.191] (9) | -0.301 [-0.308, -0.294] (9) | -0.341 [-0.352, -0.330] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n10 | 10 | 0.143 [0.128, 0.158] (10) | 0.828 [0.776, 0.880] (10) | 0.946 [0.936, 0.956] (10) | -0.022 [-0.046, 0.002] (10) | 0.015 [-0.040, 0.070] (10) | — (0) | — (0) | -0.512 [-0.564, -0.460] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n100 | 10 | 1.267 [1.202, 1.332] (10) | 0.737 [0.700, 0.774] (10) | 0.852 [0.839, 0.865] (10) | -0.363 [-0.458, -0.268] (10) | -0.063 [-0.080, -0.046] (10) | -0.014 [-0.033, 0.004] (10) | -0.263 [-0.300, -0.226] (10) | -0.182 [-0.199, -0.165] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n28 | 10 | 0.366 [0.348, 0.384] (10) | 0.825 [0.788, 0.863] (10) | 0.908 [0.890, 0.926] (10) | -0.139 [-0.184, -0.094] (10) | -0.033 [-0.056, -0.009] (10) | — (0) | — (0) | -0.504 [-0.540, -0.468] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n46 | 10 | 0.587 [0.548, 0.626] (10) | 0.771 [0.738, 0.805] (10) | 0.882 [0.867, 0.897] (10) | -0.192 [-0.218, -0.166] (10) | -0.038 [-0.058, -0.018] (10) | — (0) | — (0) | -0.494 [-0.516, -0.472] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n64 | 10 | 0.833 [0.787, 0.879] (10) | 0.754 [0.719, 0.789] (10) | 0.864 [0.853, 0.876] (10) | -0.212 [-0.283, -0.141] (10) | -0.050 [-0.068, -0.031] (10) | — (0) | — (0) | -0.393 [-0.423, -0.363] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n82 | 10 | 1.076 [1.048, 1.105] (10) | 0.737 [0.712, 0.763] (10) | 0.858 [0.848, 0.869] (10) | -0.306 [-0.362, -0.250] (10) | -0.069 [-0.081, -0.056] (10) | -0.137 [-0.159, -0.115] (10) | -0.263 [-0.288, -0.237] (10) | -0.280 [-0.301, -0.259] (10) | not established on the experiment code |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n10 | 10 | 0.135 [0.123, 0.148] (10) | 0.857 [0.800, 0.915] (10) | 0.988 [0.979, 0.997] (10) | -0.046 [-0.077, -0.016] (10) | -0.017 [-0.076, 0.043] (10) | — (0) | — (0) | -0.483 [-0.540, -0.425] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n100 | 10 | 1.273 [1.210, 1.336] (10) | 0.761 [0.723, 0.800] (10) | 0.873 [0.865, 0.882] (10) | -0.389 [-0.486, -0.292] (10) | -0.057 [-0.076, -0.038] (10) | 0.014 [-0.004, 0.032] (10) | -0.237 [-0.274, -0.201] (10) | -0.154 [-0.173, -0.136] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n28 | 10 | 0.359 [0.339, 0.379] (10) | 0.850 [0.809, 0.892] (10) | 0.942 [0.930, 0.954] (10) | -0.160 [-0.205, -0.114] (10) | -0.051 [-0.073, -0.028] (10) | — (0) | — (0) | -0.480 [-0.520, -0.439] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n46 | 10 | 0.586 [0.549, 0.623] (10) | 0.791 [0.758, 0.824] (10) | 0.914 [0.903, 0.925] (10) | -0.202 [-0.227, -0.177] (10) | -0.053 [-0.075, -0.031] (10) | — (0) | — (0) | -0.475 [-0.498, -0.452] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n64 | 10 | 0.846 [0.800, 0.893] (10) | 0.771 [0.731, 0.810] (10) | 0.888 [0.877, 0.900] (10) | -0.231 [-0.309, -0.154] (10) | -0.061 [-0.081, -0.041] (10) | — (0) | — (0) | -0.370 [-0.399, -0.340] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n82 | 10 | 1.086 [1.045, 1.127] (10) | 0.755 [0.728, 0.783] (10) | 0.877 [0.864, 0.890] (10) | -0.319 [-0.392, -0.246] (10) | -0.067 [-0.083, -0.050] (10) | -0.113 [-0.136, -0.090] (10) | -0.245 [-0.272, -0.217] (10) | -0.257 [-0.277, -0.237] (10) | not established on the experiment code |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n10 | 10 | 0.142 [0.127, 0.158] (10) | 0.822 [0.772, 0.873] (10) | 0.940 [0.928, 0.951] (10) | -0.019 [-0.040, 0.002] (10) | 0.019 [-0.040, 0.077] (10) | — (0) | — (0) | -0.517 [-0.568, -0.467] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n100 | 10 | 1.300 [1.252, 1.348] (10) | 0.662 [0.629, 0.696] (10) | 0.754 [0.734, 0.774] (10) | -0.312 [-0.381, -0.243] (10) | -0.045 [-0.066, -0.025] (10) | -0.069 [-0.089, -0.049] (10) | -0.337 [-0.371, -0.304] (10) | -0.240 [-0.260, -0.219] (10) | not established on the experiment code |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n28 | 10 | 0.368 [0.350, 0.386] (10) | 0.795 [0.759, 0.830] (10) | 0.870 [0.853, 0.888] (10) | -0.125 [-0.171, -0.079] (10) | -0.022 [-0.054, 0.011] (10) | — (0) | — (0) | -0.534 [-0.569, -0.500] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n46 | 10 | 0.581 [0.543, 0.619] (10) | 0.745 [0.712, 0.779] (10) | 0.855 [0.837, 0.873] (10) | -0.182 [-0.207, -0.158] (10) | -0.048 [-0.068, -0.029] (10) | — (0) | — (0) | -0.523 [-0.547, -0.498] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n64 | 10 | 0.836 [0.797, 0.874] (10) | 0.710 [0.676, 0.744] (10) | 0.812 [0.794, 0.830] (10) | -0.188 [-0.248, -0.128] (10) | -0.052 [-0.068, -0.036] (10) | — (0) | — (0) | -0.436 [-0.460, -0.412] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n82 | 10 | 1.090 [1.057, 1.123] (10) | 0.680 [0.658, 0.702] (10) | 0.781 [0.767, 0.796] (10) | -0.256 [-0.298, -0.213] (10) | -0.046 [-0.060, -0.033] (10) | -0.185 [-0.206, -0.164] (10) | -0.320 [-0.342, -0.298] (10) | -0.330 [-0.348, -0.312] (10) | not established on the experiment code |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n10 | 10 | 0.136 [0.123, 0.149] (10) | 0.852 [0.795, 0.910] (10) | 0.982 [0.970, 0.994] (10) | -0.046 [-0.076, -0.016] (10) | -0.022 [-0.080, 0.036] (10) | — (0) | — (0) | -0.488 [-0.545, -0.430] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n100 | 10 | 1.157 [1.110, 1.204] (10) | 0.711 [0.665, 0.756] (10) | 0.823 [0.808, 0.838] (10) | -0.270 [-0.348, -0.191] (10) | -0.037 [-0.056, -0.018] (10) | -0.108 [-0.135, -0.081] (10) | -0.289 [-0.335, -0.244] (10) | -0.264 [-0.293, -0.234] (10) | not established on the experiment code |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n28 | 10 | 0.361 [0.344, 0.379] (10) | 0.832 [0.795, 0.869] (10) | 0.918 [0.904, 0.933] (10) | -0.149 [-0.192, -0.106] (10) | -0.043 [-0.061, -0.026] (10) | — (0) | — (0) | -0.498 [-0.534, -0.462] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n46 | 10 | 0.593 [0.561, 0.625] (10) | 0.764 [0.733, 0.795] (10) | 0.878 [0.867, 0.888] (10) | -0.178 [-0.200, -0.156] (10) | -0.058 [-0.076, -0.040] (10) | — (0) | — (0) | -0.499 [-0.523, -0.476] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n64 | 10 | 0.808 [0.771, 0.846] (10) | 0.751 [0.705, 0.797] (10) | 0.853 [0.841, 0.864] (10) | -0.196 [-0.265, -0.127] (10) | -0.063 [-0.080, -0.046] (10) | — (0) | — (0) | -0.409 [-0.442, -0.377] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n82 | 10 | 1.009 [0.963, 1.054] (10) | 0.733 [0.702, 0.765] (10) | 0.836 [0.817, 0.855] (10) | -0.263 [-0.314, -0.212] (10) | -0.039 [-0.058, -0.020] (10) | -0.185 [-0.217, -0.152] (6) | -0.284 [-0.321, -0.246] (6) | -0.320 [-0.344, -0.296] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n10 | 10 | 0.091 [0.083, 0.100] (10) | 1.248 [1.175, 1.322] (10) | 0.963 [0.954, 0.972] (10) | -0.100 [-0.125, -0.075] (10) | -0.055 [-0.179, 0.070] (10) | — (0) | — (0) | -0.092 [-0.165, -0.018] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n100 | 10 | 0.871 [0.830, 0.912] (10) | 1.139 [1.109, 1.170] (10) | 0.889 [0.882, 0.895] (10) | -0.728 [-0.779, -0.678] (10) | -0.130 [-0.161, -0.100] (10) | — (0) | — (0) | 0.012 [-0.005, 0.029] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n28 | 10 | 0.232 [0.221, 0.243] (10) | 1.233 [1.200, 1.266] (10) | 0.931 [0.917, 0.945] (10) | -0.259 [-0.291, -0.226] (10) | -0.139 [-0.224, -0.054] (10) | — (0) | — (0) | -0.107 [-0.139, -0.074] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n46 | 10 | 0.384 [0.363, 0.404] (10) | 1.168 [1.140, 1.196] (10) | 0.913 [0.903, 0.924] (10) | -0.366 [-0.402, -0.329] (10) | -0.130 [-0.165, -0.094] (10) | — (0) | — (0) | -0.158 [-0.185, -0.132] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n64 | 10 | 0.567 [0.538, 0.596] (10) | 1.156 [1.123, 1.188] (10) | 0.903 [0.895, 0.912] (10) | -0.536 [-0.588, -0.483] (10) | -0.140 [-0.194, -0.087] (10) | — (0) | — (0) | -0.118 [-0.143, -0.094] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n82 | 10 | 0.732 [0.702, 0.762] (10) | 1.141 [1.119, 1.164] (10) | 0.890 [0.878, 0.901] (10) | -0.656 [-0.694, -0.617] (10) | -0.114 [-0.130, -0.098] (10) | — (0) | — (0) | -0.058 [-0.074, -0.042] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n10 | 10 | 0.085 [0.077, 0.093] (10) | 1.291 [1.203, 1.379] (10) | 0.997 [0.994, 1.001] (10) | -0.106 [-0.130, -0.083] (10) | -0.120 [-0.286, 0.045] (9) | — (0) | — (0) | -0.049 [-0.137, 0.039] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n100 | 10 | 0.850 [0.806, 0.894] (10) | 1.159 [1.126, 1.191] (10) | 0.910 [0.904, 0.916] (10) | -0.813 [-0.873, -0.754] (10) | -0.154 [-0.191, -0.117] (10) | — (0) | — (0) | 0.020 [0.005, 0.034] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n28 | 10 | 0.220 [0.206, 0.233] (10) | 1.264 [1.232, 1.297] (10) | 0.963 [0.957, 0.970] (10) | -0.282 [-0.315, -0.249] (10) | -0.209 [-0.305, -0.113] (10) | — (0) | — (0) | -0.075 [-0.107, -0.043] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n46 | 10 | 0.370 [0.346, 0.395] (10) | 1.199 [1.164, 1.235] (10) | 0.948 [0.938, 0.957] (10) | -0.413 [-0.448, -0.378] (10) | -0.161 [-0.205, -0.117] (10) | — (0) | — (0) | -0.129 [-0.162, -0.097] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n64 | 10 | 0.548 [0.517, 0.579] (10) | 1.177 [1.140, 1.214] (10) | 0.924 [0.916, 0.931] (10) | -0.588 [-0.647, -0.528] (10) | -0.143 [-0.195, -0.091] (10) | — (0) | — (0) | -0.104 [-0.132, -0.076] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n82 | 10 | 0.712 [0.678, 0.747] (10) | 1.163 [1.138, 1.188] (10) | 0.914 [0.905, 0.923] (10) | -0.721 [-0.768, -0.674] (10) | -0.140 [-0.166, -0.114] (10) | — (0) | — (0) | -0.046 [-0.063, -0.030] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n10 | 10 | 0.092 [0.084, 0.101] (10) | 1.238 [1.167, 1.310] (10) | 0.955 [0.942, 0.967] (10) | -0.097 [-0.122, -0.072] (10) | -0.042 [-0.160, 0.077] (10) | — (0) | — (0) | -0.102 [-0.173, -0.030] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n100 | 10 | 0.937 [0.891, 0.984] (10) | 1.058 [1.024, 1.093] (10) | 0.817 [0.804, 0.830] (10) | -0.652 [-0.686, -0.618] (10) | -0.106 [-0.131, -0.081] (10) | 0.081 — (1) | -0.032 — (1) | -0.034 [-0.048, -0.019] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n28 | 10 | 0.239 [0.226, 0.251] (10) | 1.198 [1.165, 1.230] (10) | 0.902 [0.889, 0.915] (10) | -0.245 [-0.277, -0.214] (10) | -0.115 [-0.185, -0.045] (10) | — (0) | — (0) | -0.142 [-0.174, -0.109] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n46 | 10 | 0.394 [0.371, 0.417] (10) | 1.135 [1.102, 1.168] (10) | 0.884 [0.873, 0.895] (10) | -0.333 [-0.369, -0.298] (10) | -0.130 [-0.158, -0.101] (10) | — (0) | — (0) | -0.189 [-0.220, -0.159] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n64 | 10 | 0.588 [0.555, 0.621] (10) | 1.111 [1.080, 1.143] (10) | 0.864 [0.846, 0.882] (10) | -0.482 [-0.520, -0.444] (10) | -0.114 [-0.144, -0.083] (10) | — (0) | — (0) | -0.154 [-0.175, -0.133] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n82 | 10 | 0.771 [0.743, 0.799] (10) | 1.074 [1.055, 1.093] (10) | 0.832 [0.822, 0.843] (10) | -0.570 [-0.597, -0.543] (10) | -0.096 [-0.110, -0.082] (10) | — (0) | — (0) | -0.106 [-0.121, -0.092] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n10 | 10 | 0.086 [0.078, 0.094] (10) | 1.288 [1.200, 1.376] (10) | 0.995 [0.989, 1.001] (10) | -0.106 [-0.130, -0.082] (10) | -0.123 [-0.288, 0.042] (9) | — (0) | — (0) | -0.052 [-0.140, 0.036] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n100 | 10 | 0.825 [0.783, 0.867] (10) | 1.120 [1.083, 1.156] (10) | 0.875 [0.860, 0.890] (10) | -0.646 [-0.687, -0.605] (10) | -0.121 [-0.149, -0.093] (10) | — (0) | — (0) | -0.032 [-0.051, -0.014] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n28 | 10 | 0.225 [0.211, 0.238] (10) | 1.240 [1.208, 1.271] (10) | 0.941 [0.930, 0.952] (10) | -0.275 [-0.306, -0.245] (10) | -0.193 [-0.283, -0.102] (10) | — (0) | — (0) | -0.100 [-0.131, -0.069] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n46 | 10 | 0.374 [0.354, 0.395] (10) | 1.181 [1.147, 1.215] (10) | 0.927 [0.920, 0.935] (10) | -0.394 [-0.424, -0.365] (10) | -0.147 [-0.187, -0.107] (10) | — (0) | — (0) | -0.147 [-0.179, -0.115] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n64 | 10 | 0.550 [0.519, 0.582] (10) | 1.162 [1.124, 1.199] (10) | 0.902 [0.890, 0.913] (10) | -0.529 [-0.579, -0.479] (10) | -0.124 [-0.172, -0.077] (10) | — (0) | — (0) | -0.118 [-0.145, -0.091] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n82 | 10 | 0.702 [0.663, 0.741] (10) | 1.141 [1.105, 1.178] (10) | 0.884 [0.867, 0.901] (10) | -0.598 [-0.638, -0.557] (10) | -0.120 [-0.160, -0.080] (10) | — (0) | — (0) | -0.073 [-0.096, -0.049] (10) | not measurable |

</details>

<details>
<summary>reservoir · 270 episodes</summary>

Aggregate JSON SHA-256 `331d18e19b8386f3f1f8d83507cae2a441be7af75a5c5065341f7a70ffcd730e`.

**Fundamental**

| Setting | Geometry | Episodes | density m2 | forward speed m s | forward speed over v0 | late minus early density m2 | late minus early speed m s | delta lower m s | delta upper m s | delta weidmann m s | Diagnostic criterion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| development default | reservoir_n120 | 10 | 0.940 [0.936, 0.945] (10) | 0.580 [0.575, 0.585] (10) | 0.893 [0.885, 0.901] (10) | 0.002 [-0.006, 0.010] (10) | 0.009 [0.006, 0.013] (10) | — (0) | — (0) | -0.510 [-0.514, -0.505] (10) | not measurable |
| development default | reservoir_n154 | 10 | 1.209 [1.196, 1.221] (10) | 0.574 [0.571, 0.578] (10) | 0.883 [0.878, 0.889] (10) | 0.005 [-0.005, 0.016] (10) | 0.001 [-0.004, 0.006] (10) | -0.209 [-0.218, -0.201] (10) | -0.426 [-0.429, -0.422] (10) | -0.374 [-0.381, -0.366] (10) | not established on the experiment code |
| development default | reservoir_n184 | 10 | 1.435 [1.423, 1.448] (10) | 0.575 [0.572, 0.578] (10) | 0.885 [0.880, 0.890] (10) | 0.001 [-0.008, 0.010] (10) | 0.007 [0.002, 0.011] (10) | -0.084 [-0.090, -0.078] (10) | -0.380 [-0.389, -0.370] (10) | -0.261 [-0.267, -0.255] (10) | not established on the experiment code |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n120 | 10 | 0.934 [0.896, 0.973] (10) | 0.818 [0.789, 0.846] (10) | 0.895 [0.880, 0.909] (10) | -0.039 [-0.105, 0.028] (10) | 0.013 [-0.003, 0.029] (10) | -0.158 — (1) | -0.250 — (1) | -0.276 [-0.295, -0.257] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n154 | 10 | 1.208 [1.152, 1.264] (10) | 0.787 [0.758, 0.816] (10) | 0.881 [0.867, 0.894] (10) | -0.017 [-0.084, 0.050] (10) | 0.008 [-0.007, 0.024] (10) | 0.000 [-0.027, 0.028] (10) | -0.213 [-0.242, -0.184] (10) | -0.162 [-0.187, -0.138] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n184 | 10 | 1.422 [1.371, 1.472] (10) | 0.792 [0.773, 0.810] (10) | 0.894 [0.887, 0.900] (10) | 0.020 [-0.044, 0.084] (10) | 0.003 [-0.014, 0.020] (10) | 0.124 [0.088, 0.161] (10) | -0.169 [-0.215, -0.123] (10) | -0.052 [-0.088, -0.015] (10) | met |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n120 | 10 | 0.930 [0.890, 0.969] (10) | 0.831 [0.806, 0.855] (10) | 0.909 [0.899, 0.918] (10) | -0.056 [-0.135, 0.022] (10) | 0.010 [-0.008, 0.028] (10) | -0.138 — (1) | -0.233 — (1) | -0.265 [-0.287, -0.244] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n154 | 10 | 1.208 [1.158, 1.258] (10) | 0.804 [0.775, 0.832] (10) | 0.894 [0.885, 0.903] (10) | -0.025 [-0.089, 0.039] (10) | 0.023 [0.010, 0.035] (10) | 0.018 [-0.010, 0.045] (10) | -0.196 [-0.225, -0.168] (10) | -0.145 [-0.171, -0.119] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n184 | 10 | 1.395 [1.353, 1.438] (10) | 0.810 [0.790, 0.829] (10) | 0.905 [0.897, 0.912] (10) | -0.029 [-0.091, 0.032] (10) | 0.010 [-0.007, 0.028] (10) | 0.130 [0.095, 0.165] (10) | -0.165 [-0.200, -0.129] (10) | -0.046 [-0.080, -0.011] (10) | met |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n120 | 10 | 0.936 [0.893, 0.979] (10) | 0.790 [0.759, 0.821] (10) | 0.863 [0.846, 0.880] (10) | -0.037 [-0.100, 0.027] (10) | 0.008 [-0.012, 0.028] (10) | -0.190 — (1) | -0.281 — (1) | -0.302 [-0.327, -0.277] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n154 | 10 | 1.203 [1.148, 1.258] (10) | 0.741 [0.715, 0.767] (10) | 0.831 [0.816, 0.846] (10) | -0.032 [-0.076, 0.013] (10) | 0.008 [-0.007, 0.024] (10) | -0.048 [-0.075, -0.021] (10) | -0.259 [-0.285, -0.233] (10) | -0.210 [-0.234, -0.186] (10) | not established on the experiment code |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n184 | 10 | 1.410 [1.364, 1.457] (10) | 0.727 [0.709, 0.746] (10) | 0.819 [0.810, 0.829] (10) | -0.002 [-0.047, 0.043] (10) | -0.003 [-0.013, 0.007] (10) | 0.055 [0.018, 0.091] (10) | -0.238 [-0.277, -0.198] (10) | -0.121 [-0.157, -0.086] (10) | met |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n120 | 10 | 0.888 [0.860, 0.916] (10) | 0.818 [0.784, 0.852] (10) | 0.883 [0.872, 0.894] (10) | -0.052 [-0.114, 0.009] (10) | 0.009 [-0.025, 0.044] (10) | — (0) | — (0) | -0.300 [-0.325, -0.276] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n154 | 10 | 1.075 [1.051, 1.098] (10) | 0.775 [0.741, 0.810] (10) | 0.868 [0.856, 0.880] (10) | -0.079 [-0.120, -0.039] (10) | 0.007 [-0.012, 0.026] (10) | -0.100 [-0.121, -0.080] (10) | -0.225 [-0.259, -0.190] (10) | -0.243 [-0.267, -0.219] (10) | not established on the experiment code |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n184 | 10 | 1.193 [1.159, 1.228] (10) | 0.761 [0.743, 0.779] (10) | 0.864 [0.855, 0.872] (10) | -0.097 [-0.152, -0.043] (10) | 0.003 [-0.025, 0.030] (10) | -0.033 [-0.068, 0.002] (10) | -0.239 [-0.257, -0.221] (10) | -0.195 [-0.226, -0.164] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n120 | 10 | 0.884 [0.852, 0.916] (10) | 1.249 [1.226, 1.273] (10) | 0.931 [0.922, 0.939] (10) | -0.089 [-0.145, -0.032] (10) | -0.027 [-0.048, -0.006] (10) | — (0) | — (0) | 0.129 [0.107, 0.151] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n154 | 10 | 1.175 [1.129, 1.221] (10) | 1.227 [1.205, 1.250] (10) | 0.923 [0.915, 0.931] (10) | -0.053 [-0.144, 0.038] (10) | -0.007 [-0.034, 0.020] (10) | 0.421 [0.399, 0.443] (10) | 0.227 [0.205, 0.250] (10) | 0.262 [0.243, 0.281] (10) | not established on the experiment code |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n184 | 10 | 1.404 [1.374, 1.434] (10) | 1.229 [1.198, 1.260] (10) | 0.928 [0.924, 0.932] (10) | -0.048 [-0.093, -0.002] (10) | -0.003 [-0.030, 0.023] (10) | 0.554 [0.521, 0.587] (10) | 0.251 [0.214, 0.288] (10) | 0.378 [0.345, 0.411] (10) | not established on the experiment code |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n120 | 10 | 0.894 [0.859, 0.929] (10) | 1.262 [1.239, 1.286] (10) | 0.939 [0.932, 0.947] (10) | -0.080 [-0.148, -0.012] (10) | -0.027 [-0.053, -0.002] (10) | — (0) | — (0) | 0.147 [0.124, 0.171] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n154 | 10 | 1.162 [1.119, 1.206] (10) | 1.249 [1.228, 1.269] (10) | 0.934 [0.929, 0.940] (10) | -0.056 [-0.148, 0.036] (10) | -0.000 [-0.034, 0.033] (10) | 0.434 [0.413, 0.455] (10) | 0.249 [0.228, 0.269] (10) | 0.277 [0.259, 0.294] (10) | not established on the experiment code |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n184 | 10 | 1.399 [1.365, 1.432] (10) | 1.248 [1.219, 1.278] (10) | 0.935 [0.930, 0.941] (10) | -0.052 [-0.103, 0.000] (10) | 0.007 [-0.022, 0.036] (10) | 0.570 [0.540, 0.601] (10) | 0.272 [0.238, 0.305] (10) | 0.395 [0.364, 0.425] (10) | not established on the experiment code |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n120 | 10 | 0.889 [0.860, 0.919] (10) | 1.214 [1.186, 1.241] (10) | 0.904 [0.892, 0.915] (10) | -0.090 [-0.144, -0.037] (10) | -0.023 [-0.047, 0.001] (10) | — (0) | — (0) | 0.096 [0.073, 0.119] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n154 | 10 | 1.172 [1.123, 1.221] (10) | 1.174 [1.147, 1.201] (10) | 0.882 [0.870, 0.894] (10) | -0.040 [-0.118, 0.037] (10) | -0.017 [-0.039, 0.005] (10) | 0.366 [0.343, 0.388] (10) | 0.174 [0.147, 0.201] (10) | 0.207 [0.188, 0.227] (10) | not established on the experiment code |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n184 | 10 | 1.395 [1.366, 1.425] (10) | 1.158 [1.131, 1.185] (10) | 0.874 [0.870, 0.879] (10) | -0.051 [-0.085, -0.017] (10) | -0.012 [-0.038, 0.014] (10) | 0.478 [0.448, 0.508] (10) | 0.179 [0.147, 0.210] (10) | 0.302 [0.273, 0.332] (10) | not established on the experiment code |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n120 | 10 | 0.852 [0.825, 0.880] (10) | 1.261 [1.238, 1.284] (10) | 0.925 [0.918, 0.933] (10) | -0.077 [-0.129, -0.025] (10) | -0.023 [-0.046, 0.000] (10) | — (0) | — (0) | 0.123 [0.102, 0.145] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n154 | 10 | 1.055 [1.012, 1.099] (10) | 1.238 [1.205, 1.271] (10) | 0.917 [0.906, 0.928] (10) | -0.100 [-0.168, -0.032] (10) | 0.004 [-0.021, 0.030] (10) | 0.356 [0.322, 0.391] (7) | 0.225 [0.179, 0.270] (7) | 0.209 [0.186, 0.232] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n184 | 10 | 1.195 [1.166, 1.223] (10) | 1.213 [1.184, 1.242] (10) | 0.911 [0.906, 0.915] (10) | -0.103 [-0.147, -0.059] (10) | 0.001 [-0.035, 0.038] (10) | 0.420 [0.386, 0.455] (10) | 0.213 [0.184, 0.242] (10) | 0.258 [0.225, 0.291] (10) | not established on the experiment code |

</details>

<details>
<summary>head_on · 450 episodes</summary>

Aggregate JSON SHA-256 `ad24213542c1b4ff05c93fc57169bacf478ee057b4e73209707c285b8b8c797d`.

**Head on**

| Setting | Geometry | Episodes | passed on opposite side | signed passing lateral m | longitudinal gap at crossover m | closest center distance m | overlap collision disc | overlap force disc | other encounter criteria met | Diagnostic criterion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| development default | offset_0.00 | 10 | — (0) | — (0) | — (0) | 0.610 [0.608, 0.612] (10) | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | not established on the experiment code |
| development default | offset_0.15 | 10 | 10/10 [0.722, 1.000] | -0.595 [-0.596, -0.594] (10) | 5.074 [5.056, 5.092] (10) | 0.595 [0.594, 0.596] (10) | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | not established on the experiment code |
| development default | offset_0.30 | 10 | 10/10 [0.722, 1.000] | -0.584 [-0.587, -0.582] (10) | 4.272 [4.257, 4.287] (10) | 0.584 [0.582, 0.587] (10) | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | not established on the experiment code |
| development default | offset_0.45 | 10 | 10/10 [0.722, 1.000] | -0.573 [-0.575, -0.570] (10) | 3.788 [3.774, 3.801] (10) | 0.573 [0.570, 0.575] (10) | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | not established on the experiment code |
| development default | offset_0.60 | 10 | 10/10 [0.722, 1.000] | -0.559 [-0.560, -0.557] (10) | 3.437 [3.425, 3.449] (10) | 0.558 [0.557, 0.560] (10) | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | not established on the experiment code |
| angular_n=1 | offset_0.00 | 10 | — (0) | — (0) | — (0) | 0.814 [0.813, 0.816] (10) | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | met |
| angular_n=1 | offset_0.15 | 10 | 10/10 [0.722, 1.000] | -0.830 [-0.833, -0.826] (10) | 5.075 [5.057, 5.093] (10) | 0.798 [0.797, 0.800] (10) | 8/10 [0.490, 0.943] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not measurable |
| angular_n=1 | offset_0.30 | 10 | 10/10 [0.722, 1.000] | -0.814 [-0.816, -0.812] (10) | 4.275 [4.260, 4.290] (10) | 0.783 [0.781, 0.784] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not established on the experiment code |
| angular_n=1 | offset_0.45 | 10 | 10/10 [0.722, 1.000] | -0.801 [-0.804, -0.797] (10) | 3.793 [3.780, 3.807] (10) | 0.769 [0.768, 0.771] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not established on the experiment code |
| angular_n=1 | offset_0.60 | 10 | 10/10 [0.722, 1.000] | -0.785 [-0.788, -0.781] (10) | 3.445 [3.433, 3.457] (10) | 0.752 [0.750, 0.755] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not established on the experiment code |
| relative_velocity_weight=1.0 | offset_0.00 | 10 | — (0) | — (0) | — (0) | 0.682 [0.676, 0.687] (10) | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | not established on the experiment code |
| relative_velocity_weight=1.0 | offset_0.15 | 10 | 0/10 [0.000, 0.278] | 0.795 [0.792, 0.798] (10) | — (0) | 0.727 [0.724, 0.731] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not established on the experiment code |
| relative_velocity_weight=1.0 | offset_0.30 | 10 | 0/10 [0.000, 0.278] | 0.831 [0.826, 0.835] (10) | — (0) | 0.777 [0.772, 0.781] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not established on the experiment code |
| relative_velocity_weight=1.0 | offset_0.45 | 10 | 0/10 [0.000, 0.278] | 0.878 [0.875, 0.880] (10) | — (0) | 0.839 [0.836, 0.843] (10) | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | met |
| relative_velocity_weight=1.0 | offset_0.60 | 10 | 0/10 [0.000, 0.278] | 0.907 [0.906, 0.908] (10) | — (0) | 0.876 [0.875, 0.878] (10) | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | met |
| wall_factor=5.0 | offset_0.00 | 10 | — (0) | — (0) | — (0) | 0.649 [0.648, 0.651] (10) | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | not established on the experiment code |
| wall_factor=5.0 | offset_0.15 | 10 | 0/10 [0.000, 0.278] | 0.693 [0.691, 0.695] (10) | — (0) | 0.693 [0.691, 0.695] (10) | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | not established on the experiment code |
| wall_factor=5.0 | offset_0.30 | 10 | 0/10 [0.000, 0.278] | 0.738 [0.736, 0.741] (10) | — (0) | 0.738 [0.736, 0.741] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not established on the experiment code |
| wall_factor=5.0 | offset_0.45 | 10 | 0/10 [0.000, 0.278] | 0.790 [0.786, 0.793] (10) | — (0) | 0.790 [0.786, 0.793] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not established on the experiment code |
| wall_factor=5.0 | offset_0.60 | 10 | 0/10 [0.000, 0.278] | 0.846 [0.843, 0.849] (10) | — (0) | 0.846 [0.843, 0.849] (10) | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | met |
| wall_law=body_edge_exponential_v3 | offset_0.00 | 10 | — (0) | — (0) | — (0) | 0.699 [0.697, 0.702] (10) | 10/10 [0.722, 1.000] | 5/10 [0.237, 0.763] | 10/10 [0.722, 1.000] | not established on the experiment code |
| wall_law=body_edge_exponential_v3 | offset_0.15 | 10 | 0/10 [0.000, 0.278] | 0.792 [0.790, 0.794] (10) | — (0) | 0.791 [0.789, 0.793] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not established on the experiment code |
| wall_law=body_edge_exponential_v3 | offset_0.30 | 10 | 0/10 [0.000, 0.278] | 0.895 [0.892, 0.897] (10) | — (0) | 0.894 [0.892, 0.896] (10) | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | met |
| wall_law=body_edge_exponential_v3 | offset_0.45 | 10 | 0/10 [0.000, 0.278] | 1.025 [1.023, 1.027] (10) | — (0) | 1.025 [1.023, 1.027] (10) | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | met |
| wall_law=body_edge_exponential_v3 | offset_0.60 | 10 | 0/10 [0.000, 0.278] | 1.165 [1.163, 1.167] (10) | — (0) | 1.165 [1.163, 1.167] (10) | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | met |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.00 | 10 | — (0) | — (0) | — (0) | 0.574 [0.553, 0.595] (10) | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | not established on the experiment code |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.15 | 10 | 0/10 [0.000, 0.278] | 0.661 [0.639, 0.684] (10) | — (0) | 0.661 [0.639, 0.684] (10) | 10/10 [0.722, 1.000] | 9/10 [0.596, 0.982] | 10/10 [0.722, 1.000] | not established on the experiment code |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.30 | 10 | 0/10 [0.000, 0.278] | 0.757 [0.733, 0.781] (10) | — (0) | 0.757 [0.733, 0.781] (10) | 9/10 [0.596, 0.982] | 1/10 [0.018, 0.404] | 10/10 [0.722, 1.000] | not established on the experiment code |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.45 | 10 | 0/10 [0.000, 0.278] | 0.864 [0.838, 0.891] (10) | — (0) | 0.864 [0.838, 0.891] (10) | 1/10 [0.018, 0.404] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | met |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.60 | 10 | 0/10 [0.000, 0.278] | 0.988 [0.953, 1.022] (10) | — (0) | 0.988 [0.953, 1.022] (10) | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | met |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.00 | 10 | — (0) | — (0) | — (0) | 0.769 [0.741, 0.797] (10) | 9/10 [0.596, 0.982] | 1/10 [0.018, 0.404] | 10/10 [0.722, 1.000] | not established on the experiment code |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.15 | 10 | 0/10 [0.000, 0.278] | 0.846 [0.816, 0.875] (10) | — (0) | 0.846 [0.816, 0.875] (10) | 1/10 [0.018, 0.404] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | met |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.30 | 10 | 0/10 [0.000, 0.278] | 0.931 [0.900, 0.962] (10) | — (0) | 0.931 [0.900, 0.962] (10) | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | met |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.45 | 10 | 0/10 [0.000, 0.278] | 1.022 [0.991, 1.053] (10) | — (0) | 1.022 [0.991, 1.053] (10) | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | met |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.60 | 10 | 0/10 [0.000, 0.278] | 1.121 [1.087, 1.154] (10) | — (0) | 1.120 [1.087, 1.154] (10) | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | met |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.00 | 10 | — (0) | — (0) | — (0) | 0.508 [0.496, 0.519] (10) | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | not established on the experiment code |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.15 | 10 | 0/10 [0.000, 0.278] | 0.591 [0.579, 0.603] (10) | — (0) | 0.591 [0.579, 0.603] (10) | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | 10/10 [0.722, 1.000] | not established on the experiment code |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.30 | 10 | 0/10 [0.000, 0.278] | 0.683 [0.670, 0.696] (10) | — (0) | 0.683 [0.670, 0.696] (10) | 10/10 [0.722, 1.000] | 9/10 [0.596, 0.982] | 10/10 [0.722, 1.000] | not established on the experiment code |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.45 | 10 | 0/10 [0.000, 0.278] | 0.784 [0.770, 0.798] (10) | — (0) | 0.784 [0.770, 0.798] (10) | 9/10 [0.596, 0.982] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not established on the experiment code |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.60 | 10 | 0/10 [0.000, 0.278] | 0.895 [0.880, 0.910] (10) | — (0) | 0.895 [0.880, 0.910] (10) | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | met |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.00 | 10 | — (0) | — (0) | — (0) | 0.676 [0.660, 0.693] (10) | 10/10 [0.722, 1.000] | 9/10 [0.596, 0.982] | 10/10 [0.722, 1.000] | not established on the experiment code |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.15 | 10 | 0/10 [0.000, 0.278] | 0.751 [0.734, 0.767] (10) | — (0) | 0.751 [0.734, 0.767] (10) | 10/10 [0.722, 1.000] | 1/10 [0.018, 0.404] | 10/10 [0.722, 1.000] | not established on the experiment code |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.30 | 10 | 0/10 [0.000, 0.278] | 0.833 [0.816, 0.851] (10) | — (0) | 0.833 [0.816, 0.851] (10) | 1/10 [0.018, 0.404] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | met |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.45 | 10 | 0/10 [0.000, 0.278] | 0.921 [0.903, 0.938] (10) | — (0) | 0.921 [0.903, 0.938] (10) | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | met |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.60 | 10 | 0/10 [0.000, 0.278] | 1.017 [0.998, 1.036] (10) | — (0) | 1.017 [0.998, 1.036] (10) | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | met |

</details>

<details>
<summary>lanes-default · 240 episodes</summary>

Aggregate JSON SHA-256 `e3d312a222ab4c2bf61952fc288466ece418850011f279860a59c7f03d89af77`.

**Lanes**

| Setting | Geometry | Episodes | overlap lane index | overlap band purity | eligible overlap s | Diagnostic criterion |
| --- | --- | --- | --- | --- | --- | --- |
| development default | 16x3.5 | 30 | 0.396 [0.334, 0.458] (30) | 0.567 [0.539, 0.594] (30) | 16.370 [15.859, 16.881] (30) | not established on the experiment code |
| development default | 16x3.5_force_off | 30 | 0.152 [0.103, 0.201] (30) | 0.175 [0.128, 0.222] (30) | 6.380 [6.225, 6.535] (30) | not established on the experiment code |
| development default | 16x5 | 30 | 0.209 [0.178, 0.241] (30) | 0.480 [0.450, 0.511] (30) | 14.100 [13.717, 14.483] (30) | not established on the experiment code |
| development default | 16x5_force_off | 30 | 0.154 [0.104, 0.204] (30) | 0.175 [0.128, 0.222] (30) | 6.373 [6.223, 6.524] (30) | not established on the experiment code |
| development default | 24x3.5 | 30 | 0.374 [0.307, 0.440] (30) | 0.620 [0.594, 0.646] (30) | 18.677 [18.113, 19.240] (30) | not established on the experiment code |
| development default | 24x3.5_force_off | 30 | 0.171 [0.131, 0.211] (30) | 0.207 [0.172, 0.243] (30) | 9.827 [9.588, 10.065] (30) | not established on the experiment code |
| development default | 24x5 | 30 | 0.278 [0.224, 0.332] (30) | 0.567 [0.516, 0.617] (30) | 16.013 [15.594, 16.432] (30) | not established on the experiment code |
| development default | 24x5_force_off | 30 | 0.173 [0.133, 0.213] (30) | 0.207 [0.171, 0.243] (30) | 9.817 [9.589, 10.045] (30) | not established on the experiment code |

</details>

<details>
<summary>lanes-double · 60 episodes</summary>

Aggregate JSON SHA-256 `17f13730d58219f3bbf16e44a4ef85433874114f0e385f7c2bfcd39aad05b4e0`.

**Lanes**

| Setting | Geometry | Episodes | overlap lane index | overlap band purity | eligible overlap s | Diagnostic criterion |
| --- | --- | --- | --- | --- | --- | --- |
| social_factor=10.2 | 16x3.5 | 30 | 0.522 [0.464, 0.579] (30) | 0.685 [0.650, 0.719] (30) | 17.843 [17.244, 18.442] (30) | not measurable |
| social_factor=10.2 | 16x3.5_force_off | 30 | 0.152 [0.103, 0.201] (30) | 0.175 [0.128, 0.222] (30) | 6.380 [6.225, 6.535] (30) | not established on the experiment code |

</details>

<details>
<summary>exit-default · 120 episodes</summary>

Aggregate JSON SHA-256 `7224815f22b029a51f691ac6fb1ae6376d171515155d872698bc509ad7f6a72d`.

**Arching**

| Setting | Geometry | Episodes | exit density ratio | curved frame fraction | arch hit | unique exit passes | late forward crossings | Diagnostic criterion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| development default | door_0.8 | 30 | 1.629 [1.507, 1.751] (30) | 0.056 [0.032, 0.080] (30) | 0/30 [0.000, 0.114] | 0.400 [0.190, 0.610] (30) | 0.367 [0.159, 0.574] (30) | not established on the experiment code |
| development default | door_2.4 | 30 | 2.167 [2.143, 2.192] (30) | 1.000 [1.000, 1.000] (30) | 29/30 [0.833, 0.994] | 28.700 [28.438, 28.962] (30) | 9.400 [8.885, 9.915] (30) | met |
| development default | without_jambs | 30 | 2.797 [2.769, 2.825] (30) | 0.213 [0.186, 0.240] (30) | 0/30 [0.000, 0.114] | 37.633 [37.002, 38.265] (30) | 21.333 [20.303, 22.363] (30) | not established on the experiment code |
| development default | without_pedestrian_force | 30 | 0.000 [0.000, 0.000] (30) | 0.000 [0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 0.000 [0.000, 0.000] (30) | 0.000 [0.000, 0.000] (30) | not established on the experiment code |

</details>

<details>
<summary>exit-faster · 30 episodes</summary>

Aggregate JSON SHA-256 `b3cc98c871778a434935d02d4359f6c92ceae86279785034511bb28b4389e0d5`.

**Arching**

| Setting | Geometry | Episodes | exit density ratio | curved frame fraction | arch hit | unique exit passes | late forward crossings | Diagnostic criterion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mean=1.34, std=0.26 | door_0.8 | 30 | 2.307 [2.270, 2.345] (30) | 0.646 [0.584, 0.707] (30) | 24/30 [0.627, 0.905] | 13.967 [13.545, 14.388] (30) | 1.700 [1.373, 2.027] (30) | met |

</details>

#### Paired lane differences (force on minus force off)

| Social factor | Corridor (m) | Paired index difference | Paired purity difference |
| --- | --- | --- | --- |
| 5.1 | 16x3.5 | 0.244 [0.171, 0.316] (30) | 0.391 [0.343, 0.440] (30) |
| 5.1 | 16x5 | 0.055 [-0.004, 0.114] (30) | 0.305 [0.242, 0.368] (30) |
| 5.1 | 24x3.5 | 0.203 [0.121, 0.284] (30) | 0.413 [0.367, 0.459] (30) |
| 5.1 | 24x5 | 0.105 [0.035, 0.175] (30) | 0.360 [0.302, 0.417] (30) |
| 10.2 | 16x3.5 | 0.370 [0.292, 0.447] (30) | 0.509 [0.448, 0.571] (30) |

#### Constructed crossing controls

Controls JSON SHA-256 `6c94e75b5fa4ffd41c684aef5db600abc38cf9f99fe0c456b1cbd4f6cf696b2a`.

| Rotation (rad/s) | Eligible time (s) | Persistent coherence | Detected |
| ---: | ---: | ---: | --- |
| 0.00 | 2.20 | 0.000 | no |
| 0.15 | 2.20 | 0.116 | no |
| 0.20 | 2.20 | 0.155 | yes |
| -0.20 | 2.20 | 0.155 | yes |

### Original sweep checkpoints

These tables preserve the original acquisition and hashes. The historical
Seyfried comparisons outside the supported density domain and the historical
head-on verdicts use the earlier metrics. Use the corrected checkpoints for
current corridor and passing-side interpretation. The labels `reproduced`
and `not reproduced` record only whether the historical run met the
corresponding #10550 diagnostic criterion.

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

<details>
<summary>speed · 1520 episodes</summary>

Aggregate JSON SHA-256 `9ba9e9f7498336f7a887cc6d3e77d0ff2d5635d162474b5b40b4358c993580bd`.

**Fundamental**

| Setting | Geometry | Episodes | density m2 | forward speed m s | delta lower m s | delta upper m s | delta weidmann m s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mean=0.9 | n10 | 10 | 0.149 [0.144, 0.154] (10) | 0.839 [0.839, 0.839] (10) | — (0) | — (0) | -0.501 [-0.501, -0.501] (10) | not measurable |
| mean=0.9 | n100 | 10 | 1.281 [1.275, 1.287] (10) | 0.796 [0.793, 0.799] (10) | 0.056 [0.051, 0.060] (10) | -0.204 [-0.207, -0.201] (10) | -0.115 [-0.119, -0.111] (10) | reproduced |
| mean=0.9 | n28 | 10 | 0.375 [0.361, 0.390] (10) | 0.843 [0.839, 0.848] (10) | — (0) | — (0) | -0.485 [-0.489, -0.480] (10) | not measurable |
| mean=0.9 | n46 | 10 | 0.591 [0.575, 0.608] (10) | 0.822 [0.816, 0.827] (10) | — (0) | — (0) | -0.443 [-0.449, -0.437] (10) | not measurable |
| mean=0.9 | n64 | 10 | 0.833 [0.826, 0.840] (10) | 0.814 [0.811, 0.817] (10) | — (0) | — (0) | -0.334 [-0.339, -0.329] (10) | not measurable |
| mean=0.9 | n82 | 10 | 1.068 [1.050, 1.086] (10) | 0.802 [0.797, 0.806] (10) | -0.079 [-0.094, -0.065] (10) | -0.198 [-0.203, -0.194] (10) | -0.220 [-0.231, -0.210] (10) | not reproduced |
| mean=1.15 | n10 | 10 | 0.118 [0.111, 0.124] (10) | 1.086 [1.085, 1.087] (10) | — (0) | — (0) | -0.254 [-0.255, -0.253] (10) | not measurable |
| mean=1.15 | n100 | 10 | 1.036 [1.025, 1.046] (10) | 1.033 [1.030, 1.037] (10) | 0.128 [0.119, 0.137] (10) | 0.033 [0.030, 0.037] (10) | -0.005 [-0.012, 0.001] (10) | not reproduced |
| mean=1.15 | n28 | 10 | 0.301 [0.289, 0.313] (10) | 1.077 [1.073, 1.081] (10) | — (0) | — (0) | -0.259 [-0.264, -0.255] (10) | not measurable |
| mean=1.15 | n46 | 10 | 0.464 [0.446, 0.482] (10) | 1.068 [1.062, 1.073] (10) | — (0) | — (0) | -0.241 [-0.248, -0.234] (10) | not measurable |
| mean=1.15 | n64 | 10 | 0.665 [0.654, 0.675] (10) | 1.055 [1.053, 1.058] (10) | — (0) | — (0) | -0.177 [-0.183, -0.172] (10) | not measurable |
| mean=1.15 | n82 | 10 | 0.860 [0.844, 0.876] (10) | 1.040 [1.036, 1.045] (10) | — (0) | — (0) | -0.093 [-0.103, -0.083] (10) | not measurable |
| mean=1.34 | n10 | 10 | 0.091 [0.087, 0.095] (10) | 1.273 [1.271, 1.275] (10) | — (0) | — (0) | -0.067 [-0.069, -0.065] (10) | not measurable |
| mean=1.34 | n100 | 10 | 0.836 [0.822, 0.851] (10) | 1.213 [1.208, 1.217] (10) | — (0) | — (0) | 0.066 [0.059, 0.074] (10) | not measurable |
| mean=1.34 | n28 | 10 | 0.238 [0.226, 0.249] (10) | 1.261 [1.258, 1.264] (10) | — (0) | — (0) | -0.078 [-0.081, -0.075] (10) | not measurable |
| mean=1.34 | n46 | 10 | 0.365 [0.350, 0.380] (10) | 1.255 [1.248, 1.261] (10) | — (0) | — (0) | -0.075 [-0.082, -0.068] (10) | not measurable |
| mean=1.34 | n64 | 10 | 0.528 [0.518, 0.538] (10) | 1.244 [1.240, 1.248] (10) | — (0) | — (0) | -0.045 [-0.050, -0.040] (10) | not measurable |
| mean=1.34 | n82 | 10 | 0.690 [0.675, 0.706] (10) | 1.223 [1.219, 1.227] (10) | — (0) | — (0) | 0.003 [-0.007, 0.012] (10) | not measurable |
| mean=1.55 | n10 | 10 | 0.071 [0.068, 0.074] (10) | 1.480 [1.477, 1.484] (10) | — (0) | — (0) | 0.140 [0.137, 0.144] (10) | not measurable |
| mean=1.55 | n100 | 10 | 0.640 [0.629, 0.651] (10) | 1.415 [1.410, 1.419] (10) | — (0) | — (0) | 0.171 [0.165, 0.177] (10) | not measurable |
| mean=1.55 | n28 | 10 | 0.181 [0.171, 0.191] (10) | 1.468 [1.463, 1.472] (10) | — (0) | — (0) | 0.128 [0.123, 0.132] (10) | not measurable |
| mean=1.55 | n46 | 10 | 0.277 [0.265, 0.289] (10) | 1.455 [1.448, 1.462] (10) | — (0) | — (0) | 0.117 [0.110, 0.124] (10) | not measurable |
| mean=1.55 | n64 | 10 | 0.402 [0.394, 0.411] (10) | 1.449 [1.445, 1.453] (10) | — (0) | — (0) | 0.125 [0.120, 0.130] (10) | not measurable |
| mean=1.55 | n82 | 10 | 0.528 [0.515, 0.541] (10) | 1.424 [1.421, 1.428] (10) | — (0) | — (0) | 0.135 [0.128, 0.143] (10) | not measurable |

**Head on**

| Setting | Geometry | Episodes | closest center distance m | mean lateral deflection m | fixed overlap | safe avoidance | adapted overlap | adapted safe avoidance | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mean=0.9 | offset_0.00 | 10 | 0.523 [0.521, 0.525] (10) | 0.274 [0.259, 0.289] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=0.9 | offset_0.15 | 10 | 0.509 [0.506, 0.511] (10) | 0.329 [0.328, 0.331] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=0.9 | offset_0.30 | 10 | 0.492 [0.490, 0.493] (10) | 0.396 [0.395, 0.397] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=0.9 | offset_0.45 | 10 | 0.476 [0.473, 0.479] (10) | 0.463 [0.462, 0.464] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=0.9 | offset_0.60 | 10 | 0.462 [0.459, 0.464] (10) | 0.531 [0.530, 0.532] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.15 | offset_0.00 | 10 | 0.482 [0.480, 0.483] (10) | 0.256 [0.241, 0.271] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.15 | offset_0.15 | 10 | 0.493 [0.470, 0.515] (10) | 0.270 [0.239, 0.301] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.15 | offset_0.30 | 10 | 0.444 [0.442, 0.447] (10) | 0.372 [0.371, 0.373] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.15 | offset_0.45 | 10 | 0.424 [0.422, 0.426] (10) | 0.437 [0.436, 0.438] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.15 | offset_0.60 | 10 | 0.408 [0.406, 0.410] (10) | 0.504 [0.503, 0.505] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34 | offset_0.00 | 10 | 0.461 [0.459, 0.462] (10) | 0.246 [0.231, 0.261] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34 | offset_0.15 | 10 | 0.502 [0.500, 0.504] (10) | 0.213 [0.193, 0.234] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34 | offset_0.30 | 10 | 0.548 [0.546, 0.550] (10) | 0.186 [0.160, 0.211] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34 | offset_0.45 | 10 | 0.598 [0.596, 0.600] (10) | 0.159 [0.133, 0.185] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34 | offset_0.60 | 10 | 0.648 [0.646, 0.651] (10) | 0.132 [0.106, 0.157] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.55 | offset_0.00 | 10 | 0.442 [0.442, 0.443] (10) | 0.237 [0.222, 0.252] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.55 | offset_0.15 | 10 | 0.487 [0.486, 0.488] (10) | 0.205 [0.185, 0.225] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.55 | offset_0.30 | 10 | 0.535 [0.533, 0.537] (10) | 0.178 [0.154, 0.202] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.55 | offset_0.45 | 10 | 0.591 [0.589, 0.594] (10) | 0.150 [0.126, 0.173] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.55 | offset_0.60 | 10 | 0.650 [0.648, 0.652] (10) | 0.117 [0.093, 0.140] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |

**Arching**

| Setting | Geometry | Episodes | curved frame fraction | arch hit | unique exit passes | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| mean=0.9 | door_0.8 | 30 | 0.259 [0.221, 0.296] (30) | 1/30 [0.006, 0.167] | 8.267 [7.974, 8.560] (30) | not reproduced |
| mean=0.9 | door_1.2 | 30 | 0.727 [0.701, 0.754] (30) | 23/30 [0.591, 0.882] | 21.500 [21.265, 21.735] (30) | reproduced |
| mean=0.9 | door_1.8 | 30 | 0.997 [0.994, 0.999] (30) | 30/30 [0.886, 1.000] | 28.533 [28.299, 28.768] (30) | reproduced |
| mean=0.9 | door_2.4 | 30 | 0.935 [0.907, 0.962] (30) | 30/30 [0.886, 1.000] | 30.667 [30.440, 30.893] (30) | reproduced |
| mean=1.15 | door_0.8 | 30 | 0.434 [0.396, 0.472] (30) | 9/30 [0.167, 0.479] | 14.467 [14.090, 14.843] (30) | not reproduced |
| mean=1.15 | door_1.2 | 30 | 0.913 [0.892, 0.933] (30) | 29/30 [0.833, 0.994] | 25.567 [25.333, 25.800] (30) | reproduced |
| mean=1.15 | door_1.8 | 30 | 1.000 [1.000, 1.000] (30) | 30/30 [0.886, 1.000] | 29.400 [29.190, 29.610] (30) | reproduced |
| mean=1.15 | door_2.4 | 30 | 0.746 [0.701, 0.791] (30) | 29/30 [0.833, 0.994] | 31.400 [31.052, 31.748] (30) | reproduced |
| mean=1.34 | door_0.8 | 30 | 0.619 [0.567, 0.671] (30) | 19/30 [0.455, 0.781] | 15.900 [15.342, 16.458] (30) | not measurable |
| mean=1.34 | door_1.2 | 30 | 0.981 [0.968, 0.994] (30) | 30/30 [0.886, 1.000] | 25.667 [25.309, 26.025] (30) | reproduced |
| mean=1.34 | door_1.8 | 30 | 1.000 [1.000, 1.000] (30) | 30/30 [0.886, 1.000] | 29.933 [29.675, 30.192] (30) | reproduced |
| mean=1.34 | door_2.4 | 30 | 0.570 [0.509, 0.632] (30) | 21/30 [0.521, 0.833] | 31.733 [31.409, 32.058] (30) | reproduced |
| mean=1.55 | door_0.8 | 30 | 0.735 [0.687, 0.784] (30) | 16/30 [0.361, 0.698] | 16.567 [15.965, 17.169] (30) | not measurable |
| mean=1.55 | door_1.2 | 30 | 0.997 [0.992, 1.001] (30) | 30/30 [0.886, 1.000] | 25.700 [25.228, 26.172] (30) | reproduced |
| mean=1.55 | door_1.8 | 30 | 1.000 [1.000, 1.000] (30) | 30/30 [0.886, 1.000] | 29.667 [29.309, 30.025] (30) | reproduced |
| mean=1.55 | door_2.4 | 30 | 0.361 [0.299, 0.423] (30) | 7/30 [0.118, 0.409] | 32.833 [32.465, 33.201] (30) | not reproduced |

**Lanes**

| Setting | Geometry | Episodes | overlap lane index | eligible overlap s | Verdict |
| --- | --- | --- | --- | --- | --- |
| mean=0.9 | 16x3.5 | 30 | 0.390 [0.323, 0.457] (30) | 10.823 [10.510, 11.137] (30) | not reproduced |
| mean=0.9 | 16x5 | 30 | 0.195 [0.157, 0.234] (30) | 9.480 [9.240, 9.720] (30) | not reproduced |
| mean=0.9 | 24x3.5 | 30 | 0.298 [0.244, 0.352] (30) | 13.027 [12.654, 13.399] (30) | not reproduced |
| mean=0.9 | 24x5 | 30 | 0.256 [0.201, 0.311] (30) | 11.147 [10.878, 11.416] (30) | not reproduced |
| mean=1.15 | 16x3.5 | 30 | 0.343 [0.276, 0.411] (30) | 7.817 [7.611, 8.023] (30) | not reproduced |
| mean=1.15 | 16x5 | 30 | 0.153 [0.114, 0.192] (30) | 6.930 [6.743, 7.117] (30) | not reproduced |
| mean=1.15 | 24x3.5 | 30 | 0.307 [0.257, 0.356] (30) | 9.363 [9.073, 9.654] (30) | not reproduced |
| mean=1.15 | 24x5 | 30 | 0.247 [0.195, 0.298] (30) | 8.143 [7.983, 8.303] (30) | not reproduced |
| mean=1.34 | 16x3.5 | 30 | 0.332 [0.254, 0.410] (30) | 6.247 [6.000, 6.493] (30) | not reproduced |
| mean=1.34 | 16x5 | 30 | 0.173 [0.127, 0.218] (30) | 5.617 [5.490, 5.743] (30) | not reproduced |
| mean=1.34 | 24x3.5 | 30 | 0.363 [0.292, 0.435] (30) | 7.530 [7.280, 7.780] (30) | not reproduced |
| mean=1.34 | 24x5 | 30 | 0.246 [0.181, 0.311] (30) | 6.690 [6.542, 6.838] (30) | not reproduced |
| mean=1.55 | 16x3.5 | 30 | 0.341 [0.261, 0.420] (30) | 4.910 [4.753, 5.067] (30) | not reproduced |
| mean=1.55 | 16x5 | 30 | 0.159 [0.117, 0.202] (30) | 4.680 [4.569, 4.791] (30) | not reproduced |
| mean=1.55 | 24x3.5 | 30 | 0.359 [0.284, 0.433] (30) | 6.270 [6.100, 6.440] (30) | not reproduced |
| mean=1.55 | 24x5 | 30 | 0.223 [0.153, 0.293] (30) | 5.617 [5.458, 5.775] (30) | not reproduced |

**Vortex**

| Setting | Geometry | Episodes | persistent coherence | vortex hit | eligible crossing s | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| mean=0.9 | orthogonal | 30 | 0.000 [0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 6.740 [6.583, 6.897] (30) | not reproduced |
| mean=1.15 | orthogonal | 30 | 0.000 [0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 5.210 [5.098, 5.322] (30) | not reproduced |
| mean=1.34 | orthogonal | 30 | 0.000 [0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 4.353 [4.233, 4.474] (30) | not reproduced |
| mean=1.55 | orthogonal | 30 | 0.000 [0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 3.723 [3.628, 3.818] (30) | not reproduced |

</details>

<details>
<summary>spread · 760 episodes</summary>

Aggregate JSON SHA-256 `54aef81675f92a3adfbeb279d984d7ae99e86ea3acfb113fc76159e5dcbfd875`.

**Fundamental**

| Setting | Geometry | Episodes | density m2 | forward speed m s | delta lower m s | delta upper m s | delta weidmann m s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| std=0.13 | n10 | 10 | 0.158 [0.143, 0.173] (10) | 0.606 [0.574, 0.638] (10) | — (0) | — (0) | -0.734 [-0.766, -0.702] (10) | not measurable |
| std=0.13 | n100 | 10 | 1.419 [1.387, 1.452] (10) | 0.556 [0.537, 0.575] (10) | -0.111 [-0.131, -0.092] (10) | -0.408 [-0.432, -0.384] (10) | -0.288 [-0.307, -0.269] (10) | not reproduced |
| std=0.13 | n28 | 10 | 0.419 [0.405, 0.434] (10) | 0.597 [0.581, 0.613] (10) | — (0) | — (0) | -0.722 [-0.740, -0.705] (10) | not measurable |
| std=0.13 | n46 | 10 | 0.668 [0.636, 0.699] (10) | 0.567 [0.552, 0.583] (10) | — (0) | — (0) | -0.663 [-0.672, -0.655] (10) | not measurable |
| std=0.13 | n64 | 10 | 0.932 [0.907, 0.957] (10) | 0.561 [0.542, 0.580] (10) | -0.418 [-0.445, -0.392] (6) | -0.443 [-0.469, -0.418] (6) | -0.534 [-0.551, -0.516] (10) | not measurable |
| std=0.13 | n82 | 10 | 1.204 [1.180, 1.228] (10) | 0.551 [0.540, 0.561] (10) | -0.236 [-0.255, -0.218] (10) | -0.449 [-0.460, -0.439] (10) | -0.400 [-0.416, -0.383] (10) | not reproduced |
| std=0.26 | n10 | 10 | 0.153 [0.124, 0.181] (10) | 0.595 [0.522, 0.669] (10) | — (0) | — (0) | -0.745 [-0.818, -0.671] (10) | not measurable |
| std=0.26 | n100 | 10 | 1.424 [1.370, 1.479] (10) | 0.514 [0.478, 0.551] (10) | -0.152 [-0.185, -0.119] (10) | -0.441 [-0.482, -0.399] (10) | -0.328 [-0.361, -0.294] (10) | not reproduced |
| std=0.26 | n28 | 10 | 0.428 [0.410, 0.445] (10) | 0.571 [0.534, 0.609] (10) | — (0) | — (0) | -0.746 [-0.787, -0.706] (10) | not measurable |
| std=0.26 | n46 | 10 | 0.670 [0.629, 0.710] (10) | 0.536 [0.497, 0.574] (10) | — (0) | — (0) | -0.694 [-0.722, -0.665] (10) | not measurable |
| std=0.26 | n64 | 10 | 0.933 [0.888, 0.978] (10) | 0.523 [0.488, 0.557] (10) | -0.459 [-0.534, -0.383] (5) | -0.505 [-0.568, -0.443] (5) | -0.571 [-0.606, -0.537] (10) | not measurable |
| std=0.26 | n82 | 10 | 1.198 [1.157, 1.239] (10) | 0.513 [0.488, 0.537] (10) | -0.279 [-0.312, -0.245] (10) | -0.487 [-0.512, -0.463] (10) | -0.441 [-0.471, -0.410] (10) | not reproduced |

**Head on**

| Setting | Geometry | Episodes | closest center distance m | mean lateral deflection m | fixed overlap | safe avoidance | adapted overlap | adapted safe avoidance | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| std=0.13 | offset_0.00 | 10 | 0.584 [0.563, 0.605] (10) | 0.299 [0.285, 0.312] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| std=0.13 | offset_0.15 | 10 | 0.570 [0.546, 0.593] (10) | 0.360 [0.348, 0.372] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| std=0.13 | offset_0.30 | 10 | 0.555 [0.530, 0.580] (10) | 0.428 [0.415, 0.440] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| std=0.13 | offset_0.45 | 10 | 0.542 [0.518, 0.566] (10) | 0.496 [0.484, 0.508] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| std=0.13 | offset_0.60 | 10 | 0.529 [0.501, 0.556] (10) | 0.564 [0.551, 0.578] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| std=0.26 | offset_0.00 | 10 | 0.566 [0.530, 0.602] (10) | 0.291 [0.271, 0.312] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| std=0.26 | offset_0.15 | 10 | 0.559 [0.527, 0.590] (10) | 0.339 [0.298, 0.381] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| std=0.26 | offset_0.30 | 10 | 0.550 [0.518, 0.582] (10) | 0.398 [0.335, 0.461] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| std=0.26 | offset_0.45 | 10 | 0.522 [0.480, 0.564] (10) | 0.486 [0.465, 0.507] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| std=0.26 | offset_0.60 | 10 | 0.507 [0.464, 0.551] (10) | 0.554 [0.532, 0.575] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |

**Arching**

| Setting | Geometry | Episodes | curved frame fraction | arch hit | unique exit passes | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| std=0.13 | door_0.8 | 30 | 0.081 [0.051, 0.111] (30) | 0/30 [0.000, 0.114] | 0.767 [0.513, 1.020] (30) | not reproduced |
| std=0.13 | door_1.2 | 30 | 0.548 [0.508, 0.588] (30) | 21/30 [0.521, 0.833] | 11.967 [11.472, 12.462] (30) | reproduced |
| std=0.13 | door_1.8 | 30 | 0.937 [0.920, 0.955] (30) | 29/30 [0.833, 0.994] | 21.400 [21.025, 21.775] (30) | reproduced |
| std=0.13 | door_2.4 | 30 | 0.999 [0.998, 1.000] (30) | 30/30 [0.886, 1.000] | 25.467 [24.932, 26.001] (30) | reproduced |
| std=0.26 | door_0.8 | 30 | 0.298 [0.213, 0.382] (30) | 8/30 [0.142, 0.444] | 2.333 [1.989, 2.678] (30) | not reproduced |
| std=0.26 | door_1.2 | 30 | 0.634 [0.586, 0.681] (30) | 25/30 [0.664, 0.927] | 11.267 [10.748, 11.785] (30) | reproduced |
| std=0.26 | door_1.8 | 30 | 0.943 [0.920, 0.965] (30) | 30/30 [0.886, 1.000] | 17.733 [17.076, 18.391] (30) | reproduced |
| std=0.26 | door_2.4 | 30 | 0.998 [0.996, 1.001] (30) | 30/30 [0.886, 1.000] | 21.033 [20.483, 21.584] (30) | reproduced |

**Lanes**

| Setting | Geometry | Episodes | overlap lane index | eligible overlap s | Verdict |
| --- | --- | --- | --- | --- | --- |
| std=0.13 | 16x3.5 | 30 | 0.408 [0.339, 0.477] (30) | 18.493 [17.460, 19.527] (30) | not reproduced |
| std=0.13 | 16x5 | 30 | 0.375 [0.300, 0.450] (30) | 16.373 [15.472, 17.275] (30) | not reproduced |
| std=0.13 | 24x3.5 | 30 | 0.418 [0.351, 0.486] (30) | 21.010 [19.700, 22.320] (30) | not reproduced |
| std=0.13 | 24x5 | 30 | 0.317 [0.257, 0.377] (30) | 18.963 [17.926, 20.001] (30) | not reproduced |
| std=0.26 | 16x3.5 | 30 | 0.457 [0.389, 0.525] (30) | 20.267 [18.740, 21.793] (30) | not measurable |
| std=0.26 | 16x5 | 30 | 0.365 [0.290, 0.439] (30) | 19.303 [17.897, 20.710] (30) | not reproduced |
| std=0.26 | 24x3.5 | 30 | 0.416 [0.357, 0.474] (30) | 22.133 [20.579, 23.688] (30) | not reproduced |
| std=0.26 | 24x5 | 30 | 0.375 [0.306, 0.444] (30) | 21.100 [19.423, 22.777] (30) | not reproduced |

**Vortex**

| Setting | Geometry | Episodes | persistent coherence | vortex hit | eligible crossing s | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| std=0.13 | orthogonal | 30 | 0.002 [0.000, 0.003] (30) | 0/30 [0.000, 0.114] | 12.490 [11.814, 13.166] (30) | not reproduced |
| std=0.26 | orthogonal | 30 | 0.001 [-0.000, 0.001] (30) | 0/30 [0.000, 0.114] | 14.463 [13.422, 15.505] (30) | not reproduced |

</details>

<details>
<summary>relaxation · 1140 episodes</summary>

Aggregate JSON SHA-256 `101269284d10e91020715b9a303afeca2a7f568cbbf90f91882c83912f1b09a8`.

**Fundamental**

| Setting | Geometry | Episodes | density m2 | forward speed m s | delta lower m s | delta upper m s | delta weidmann m s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tau=0.25 | n10 | 10 | 0.164 [0.162, 0.166] (10) | 0.604 [0.603, 0.605] (10) | — (0) | — (0) | -0.736 [-0.737, -0.735] (10) | not measurable |
| tau=0.25 | n100 | 10 | 1.481 [1.477, 1.484] (10) | 0.584 [0.583, 0.586] (10) | -0.054 [-0.056, -0.052] (10) | -0.335 [-0.338, -0.332] (10) | -0.231 [-0.233, -0.229] (10) | not reproduced |
| tau=0.25 | n28 | 10 | 0.420 [0.402, 0.438] (10) | 0.609 [0.606, 0.612] (10) | — (0) | — (0) | -0.711 [-0.716, -0.705] (10) | not measurable |
| tau=0.25 | n46 | 10 | 0.681 [0.663, 0.698] (10) | 0.604 [0.601, 0.607] (10) | — (0) | — (0) | -0.621 [-0.628, -0.614] (10) | not measurable |
| tau=0.25 | n64 | 10 | 0.964 [0.961, 0.968] (10) | 0.588 [0.587, 0.589] (10) | -0.378 [-0.381, -0.374] (10) | -0.412 [-0.413, -0.411] (10) | -0.490 [-0.492, -0.487] (10) | not reproduced |
| tau=0.25 | n82 | 10 | 1.228 [1.209, 1.248] (10) | 0.585 [0.583, 0.586] (10) | -0.187 [-0.199, -0.175] (10) | -0.415 [-0.417, -0.414] (10) | -0.353 [-0.364, -0.343] (10) | not reproduced |
| tau=0.75 | n10 | 10 | 0.156 [0.153, 0.159] (10) | 0.605 [0.600, 0.610] (10) | — (0) | — (0) | -0.735 [-0.740, -0.730] (10) | not measurable |
| tau=0.75 | n100 | 10 | 1.412 [1.404, 1.420] (10) | 0.536 [0.531, 0.542] (10) | -0.134 [-0.141, -0.128] (10) | -0.437 [-0.446, -0.429] (10) | -0.311 [-0.318, -0.304] (10) | not reproduced |
| tau=0.75 | n28 | 10 | 0.411 [0.395, 0.427] (10) | 0.592 [0.587, 0.596] (10) | — (0) | — (0) | -0.730 [-0.734, -0.725] (10) | not measurable |
| tau=0.75 | n46 | 10 | 0.664 [0.650, 0.678] (10) | 0.562 [0.554, 0.569] (10) | — (0) | — (0) | -0.671 [-0.680, -0.663] (10) | not measurable |
| tau=0.75 | n64 | 10 | 0.931 [0.926, 0.936] (10) | 0.546 [0.538, 0.555] (10) | -0.448 [-0.459, -0.437] (8) | -0.454 [-0.464, -0.444] (8) | -0.549 [-0.558, -0.540] (10) | not measurable |
| tau=0.75 | n82 | 10 | 1.176 [1.152, 1.200] (10) | 0.539 [0.533, 0.545] (10) | -0.266 [-0.281, -0.251] (10) | -0.461 [-0.467, -0.455] (10) | -0.426 [-0.438, -0.414] (10) | not reproduced |
| tau=1.0 | n10 | 10 | 0.155 [0.152, 0.157] (10) | 0.608 [0.604, 0.611] (10) | — (0) | — (0) | -0.732 [-0.736, -0.729] (10) | not measurable |
| tau=1.0 | n100 | 10 | 1.395 [1.385, 1.404] (10) | 0.521 [0.514, 0.527] (10) | -0.159 [-0.165, -0.153] (10) | -0.467 [-0.475, -0.460] (10) | -0.335 [-0.341, -0.329] (10) | not reproduced |
| tau=1.0 | n28 | 10 | 0.410 [0.393, 0.427] (10) | 0.578 [0.572, 0.583] (10) | — (0) | — (0) | -0.744 [-0.749, -0.739] (10) | not measurable |
| tau=1.0 | n46 | 10 | 0.655 [0.641, 0.668] (10) | 0.548 [0.538, 0.558] (10) | — (0) | — (0) | -0.689 [-0.700, -0.679] (10) | not measurable |
| tau=1.0 | n64 | 10 | 0.913 [0.904, 0.923] (10) | 0.538 [0.530, 0.545] (10) | -0.456 [-0.475, -0.437] (3) | -0.459 [-0.481, -0.437] (3) | -0.567 [-0.578, -0.556] (10) | not measurable |
| tau=1.0 | n82 | 10 | 1.164 [1.145, 1.184] (10) | 0.523 [0.515, 0.531] (10) | -0.289 [-0.302, -0.276] (10) | -0.477 [-0.485, -0.469] (10) | -0.448 [-0.458, -0.437] (10) | not reproduced |

**Head on**

| Setting | Geometry | Episodes | closest center distance m | mean lateral deflection m | fixed overlap | safe avoidance | adapted overlap | adapted safe avoidance | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tau=0.25 | offset_0.00 | 10 | 0.452 [0.451, 0.454] (10) | 0.228 [0.225, 0.231] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| tau=0.25 | offset_0.15 | 10 | 0.500 [0.498, 0.502] (10) | 0.180 [0.172, 0.189] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| tau=0.25 | offset_0.30 | 10 | 0.559 [0.556, 0.562] (10) | 0.143 [0.131, 0.154] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| tau=0.25 | offset_0.45 | 10 | 0.630 [0.627, 0.633] (10) | 0.097 [0.089, 0.105] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| tau=0.25 | offset_0.60 | 10 | 0.699 [0.697, 0.701] (10) | 0.057 [0.048, 0.065] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| tau=0.75 | offset_0.00 | 10 | 0.705 [0.702, 0.707] (10) | 0.354 [0.351, 0.358] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| tau=0.75 | offset_0.15 | 10 | 0.694 [0.692, 0.697] (10) | 0.422 [0.421, 0.423] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| tau=0.75 | offset_0.30 | 10 | 0.687 [0.684, 0.689] (10) | 0.493 [0.492, 0.495] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| tau=0.75 | offset_0.45 | 10 | 0.677 [0.675, 0.679] (10) | 0.564 [0.563, 0.565] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| tau=0.75 | offset_0.60 | 10 | 0.672 [0.669, 0.674] (10) | 0.636 [0.635, 0.637] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| tau=1.0 | offset_0.00 | 10 | 0.772 [0.768, 0.775] (10) | 0.386 [0.384, 0.387] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| tau=1.0 | offset_0.15 | 10 | 0.763 [0.761, 0.765] (10) | 0.457 [0.455, 0.458] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| tau=1.0 | offset_0.30 | 10 | 0.759 [0.757, 0.761] (10) | 0.530 [0.529, 0.531] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| tau=1.0 | offset_0.45 | 10 | 0.753 [0.750, 0.755] (10) | 0.601 [0.600, 0.603] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| tau=1.0 | offset_0.60 | 10 | 0.744 [0.742, 0.746] (10) | 0.672 [0.671, 0.673] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |

**Arching**

| Setting | Geometry | Episodes | curved frame fraction | arch hit | unique exit passes | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| tau=0.25 | door_0.8 | 30 | 0.359 [0.329, 0.389] (30) | 1/30 [0.006, 0.167] | 13.733 [13.424, 14.042] (30) | not reproduced |
| tau=0.25 | door_1.2 | 30 | 0.853 [0.833, 0.872] (30) | 25/30 [0.664, 0.927] | 23.067 [22.828, 23.306] (30) | reproduced |
| tau=0.25 | door_1.8 | 30 | 0.994 [0.991, 0.997] (30) | 24/30 [0.627, 0.905] | 26.833 [26.661, 27.006] (30) | reproduced |
| tau=0.25 | door_2.4 | 30 | 0.992 [0.980, 1.004] (30) | 26/30 [0.703, 0.947] | 27.600 [27.368, 27.832] (30) | reproduced |
| tau=0.75 | door_0.8 | 30 | 0.003 [0.000, 0.005] (30) | 0/30 [0.000, 0.114] | 0.000 [0.000, 0.000] (30) | not reproduced |
| tau=0.75 | door_1.2 | 30 | 0.365 [0.321, 0.408] (30) | 3/30 [0.035, 0.256] | 4.233 [3.766, 4.700] (30) | not reproduced |
| tau=0.75 | door_1.8 | 30 | 0.839 [0.810, 0.867] (30) | 5/30 [0.073, 0.336] | 18.333 [17.962, 18.705] (30) | not reproduced |
| tau=0.75 | door_2.4 | 30 | 0.994 [0.989, 1.000] (30) | 29/30 [0.833, 0.994] | 25.633 [25.273, 25.993] (30) | reproduced |
| tau=1.0 | door_0.8 | 30 | 0.003 [-0.000, 0.007] (30) | 0/30 [0.000, 0.114] | 0.000 [0.000, 0.000] (30) | not reproduced |
| tau=1.0 | door_1.2 | 30 | 0.211 [0.172, 0.250] (30) | 0/30 [0.000, 0.114] | 0.533 [0.320, 0.747] (30) | not reproduced |
| tau=1.0 | door_1.8 | 30 | 0.788 [0.755, 0.822] (30) | 0/30 [0.000, 0.114] | 13.633 [13.273, 13.993] (30) | not reproduced |
| tau=1.0 | door_2.4 | 30 | 0.978 [0.967, 0.988] (30) | 3/30 [0.035, 0.256] | 22.200 [21.815, 22.585] (30) | not reproduced |

**Lanes**

| Setting | Geometry | Episodes | overlap lane index | eligible overlap s | Verdict |
| --- | --- | --- | --- | --- | --- |
| tau=0.25 | 16x3.5 | 30 | 0.262 [0.203, 0.320] (30) | 11.877 [11.607, 12.147] (30) | not reproduced |
| tau=0.25 | 16x5 | 30 | 0.176 [0.125, 0.227] (30) | 10.253 [9.983, 10.524] (30) | not reproduced |
| tau=0.25 | 24x3.5 | 30 | 0.279 [0.215, 0.344] (30) | 14.640 [14.256, 15.024] (30) | not reproduced |
| tau=0.25 | 24x5 | 30 | 0.213 [0.166, 0.261] (30) | 13.383 [13.066, 13.701] (30) | not reproduced |
| tau=0.75 | 16x3.5 | 30 | 0.449 [0.390, 0.508] (30) | 18.557 [17.784, 19.329] (30) | not measurable |
| tau=0.75 | 16x5 | 30 | 0.386 [0.317, 0.456] (30) | 16.727 [16.293, 17.160] (30) | not reproduced |
| tau=0.75 | 24x3.5 | 30 | 0.446 [0.384, 0.508] (30) | 20.867 [20.039, 21.695] (30) | not measurable |
| tau=0.75 | 24x5 | 30 | 0.298 [0.247, 0.349] (30) | 18.867 [18.225, 19.508] (30) | not reproduced |
| tau=1.0 | 16x3.5 | 30 | 0.451 [0.390, 0.511] (30) | 18.913 [17.934, 19.893] (30) | not measurable |
| tau=1.0 | 16x5 | 30 | 0.469 [0.394, 0.544] (30) | 17.697 [17.099, 18.294] (30) | not measurable |
| tau=1.0 | 24x3.5 | 30 | 0.432 [0.383, 0.481] (30) | 21.650 [20.645, 22.655] (30) | not reproduced |
| tau=1.0 | 24x5 | 30 | 0.379 [0.321, 0.438] (30) | 20.500 [19.673, 21.327] (30) | not reproduced |

**Vortex**

| Setting | Geometry | Episodes | persistent coherence | vortex hit | eligible crossing s | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| tau=0.25 | orthogonal | 30 | 0.000 [0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 8.130 [7.964, 8.296] (30) | not reproduced |
| tau=0.75 | orthogonal | 30 | 0.001 [-0.001, 0.002] (30) | 0/30 [0.000, 0.114] | 10.773 [10.427, 11.119] (30) | not reproduced |
| tau=1.0 | orthogonal | 30 | 0.002 [-0.002, 0.007] (30) | 0/30 [0.000, 0.114] | 11.103 [10.553, 11.653] (30) | not reproduced |

</details>

<details>
<summary>strength · 1140 episodes</summary>

Aggregate JSON SHA-256 `a66477619889472ad16d2e312ddc42740ff9575e891827147424b8e312639c00`.

**Fundamental**

| Setting | Geometry | Episodes | density m2 | forward speed m s | delta lower m s | delta upper m s | delta weidmann m s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| social_factor=2.55 | n10 | 10 | 0.161 [0.158, 0.164] (10) | 0.592 [0.591, 0.592] (10) | — (0) | — (0) | -0.748 [-0.749, -0.748] (10) | not measurable |
| social_factor=2.55 | n100 | 10 | 1.468 [1.462, 1.474] (10) | 0.575 [0.573, 0.578] (10) | -0.069 [-0.072, -0.066] (10) | -0.354 [-0.358, -0.350] (10) | -0.246 [-0.249, -0.243] (10) | not reproduced |
| social_factor=2.55 | n28 | 10 | 0.419 [0.402, 0.436] (10) | 0.612 [0.609, 0.615] (10) | — (0) | — (0) | -0.708 [-0.713, -0.702] (10) | not measurable |
| social_factor=2.55 | n46 | 10 | 0.680 [0.663, 0.696] (10) | 0.600 [0.598, 0.603] (10) | — (0) | — (0) | -0.625 [-0.633, -0.617] (10) | not measurable |
| social_factor=2.55 | n64 | 10 | 0.952 [0.948, 0.957] (10) | 0.595 [0.592, 0.597] (10) | -0.382 [-0.385, -0.378] (10) | -0.405 [-0.408, -0.403] (10) | -0.489 [-0.492, -0.487] (10) | not reproduced |
| social_factor=2.55 | n82 | 10 | 1.220 [1.199, 1.242] (10) | 0.584 [0.582, 0.586] (10) | -0.193 [-0.205, -0.180] (10) | -0.416 [-0.418, -0.414] (10) | -0.358 [-0.369, -0.348] (10) | not reproduced |
| social_factor=7.65 | n10 | 10 | 0.159 [0.157, 0.161] (10) | 0.588 [0.585, 0.590] (10) | — (0) | — (0) | -0.752 [-0.755, -0.750] (10) | not measurable |
| social_factor=7.65 | n100 | 10 | 1.425 [1.418, 1.433] (10) | 0.543 [0.542, 0.545] (10) | -0.121 [-0.124, -0.118] (10) | -0.420 [-0.425, -0.414] (10) | -0.298 [-0.301, -0.295] (10) | not reproduced |
| social_factor=7.65 | n28 | 10 | 0.410 [0.391, 0.429] (10) | 0.592 [0.587, 0.598] (10) | — (0) | — (0) | -0.729 [-0.735, -0.724] (10) | not measurable |
| social_factor=7.65 | n46 | 10 | 0.663 [0.647, 0.679] (10) | 0.572 [0.569, 0.576] (10) | — (0) | — (0) | -0.661 [-0.669, -0.653] (10) | not measurable |
| social_factor=7.65 | n64 | 10 | 0.935 [0.931, 0.939] (10) | 0.557 [0.553, 0.561] (10) | -0.434 [-0.439, -0.428] (9) | -0.443 [-0.447, -0.439] (9) | -0.536 [-0.540, -0.531] (10) | not measurable |
| social_factor=7.65 | n82 | 10 | 1.193 [1.171, 1.214] (10) | 0.548 [0.546, 0.550] (10) | -0.246 [-0.260, -0.232] (10) | -0.452 [-0.454, -0.450] (10) | -0.408 [-0.419, -0.397] (10) | not reproduced |
| social_factor=10.2 | n10 | 10 | 0.159 [0.157, 0.161] (10) | 0.588 [0.585, 0.591] (10) | — (0) | — (0) | -0.752 [-0.755, -0.749] (10) | not measurable |
| social_factor=10.2 | n100 | 10 | 1.414 [1.408, 1.421] (10) | 0.513 [0.510, 0.516] (10) | -0.157 [-0.161, -0.153] (10) | -0.459 [-0.465, -0.454] (10) | -0.334 [-0.337, -0.330] (10) | not reproduced |
| social_factor=10.2 | n28 | 10 | 0.405 [0.388, 0.422] (10) | 0.575 [0.568, 0.582] (10) | — (0) | — (0) | -0.747 [-0.755, -0.740] (10) | not measurable |
| social_factor=10.2 | n46 | 10 | 0.658 [0.642, 0.673] (10) | 0.558 [0.554, 0.563] (10) | — (0) | — (0) | -0.677 [-0.686, -0.669] (10) | not measurable |
| social_factor=10.2 | n64 | 10 | 0.923 [0.919, 0.928] (10) | 0.543 [0.540, 0.547] (10) | -0.456 [-0.471, -0.442] (3) | -0.459 [-0.478, -0.440] (3) | -0.556 [-0.560, -0.552] (10) | not measurable |
| social_factor=10.2 | n82 | 10 | 1.181 [1.164, 1.198] (10) | 0.527 [0.523, 0.532] (10) | -0.274 [-0.284, -0.264] (10) | -0.473 [-0.477, -0.468] (10) | -0.435 [-0.443, -0.426] (10) | not reproduced |

**Head on**

| Setting | Geometry | Episodes | closest center distance m | mean lateral deflection m | fixed overlap | safe avoidance | adapted overlap | adapted safe avoidance | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| social_factor=2.55 | offset_0.00 | 10 | 0.433 [0.431, 0.435] (10) | 0.226 [0.215, 0.237] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| social_factor=2.55 | offset_0.15 | 10 | 0.418 [0.415, 0.421] (10) | 0.284 [0.283, 0.286] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| social_factor=2.55 | offset_0.30 | 10 | 0.405 [0.403, 0.407] (10) | 0.353 [0.352, 0.354] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| social_factor=2.55 | offset_0.45 | 10 | 0.391 [0.389, 0.394] (10) | 0.421 [0.420, 0.422] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| social_factor=2.55 | offset_0.60 | 10 | 0.380 [0.377, 0.383] (10) | 0.490 [0.489, 0.492] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| social_factor=7.65 | offset_0.00 | 10 | 0.722 [0.719, 0.724] (10) | 0.361 [0.360, 0.363] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| social_factor=7.65 | offset_0.15 | 10 | 0.709 [0.707, 0.711] (10) | 0.430 [0.429, 0.431] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| social_factor=7.65 | offset_0.30 | 10 | 0.696 [0.694, 0.697] (10) | 0.498 [0.497, 0.499] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| social_factor=7.65 | offset_0.45 | 10 | 0.685 [0.682, 0.687] (10) | 0.568 [0.566, 0.569] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| social_factor=7.65 | offset_0.60 | 10 | 0.674 [0.673, 0.676] (10) | 0.638 [0.637, 0.638] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| social_factor=10.2 | offset_0.00 | 10 | 0.802 [0.799, 0.804] (10) | 0.402 [0.401, 0.403] (10) | 2/10 [0.057, 0.510] | 8/10 [0.490, 0.943] | 2/10 [0.057, 0.510] | 8/10 [0.490, 0.943] | not measurable |
| social_factor=10.2 | offset_0.15 | 10 | 0.790 [0.788, 0.792] (10) | 0.471 [0.470, 0.472] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| social_factor=10.2 | offset_0.30 | 10 | 0.779 [0.778, 0.780] (10) | 0.541 [0.540, 0.541] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| social_factor=10.2 | offset_0.45 | 10 | 0.766 [0.764, 0.768] (10) | 0.609 [0.608, 0.610] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| social_factor=10.2 | offset_0.60 | 10 | 0.756 [0.754, 0.759] (10) | 0.679 [0.678, 0.680] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |

**Arching**

| Setting | Geometry | Episodes | curved frame fraction | arch hit | unique exit passes | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| social_factor=2.55 | door_0.8 | 30 | 0.000 [-0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 0.000 [0.000, 0.000] (30) | not reproduced |
| social_factor=2.55 | door_1.2 | 30 | 0.526 [0.482, 0.570] (30) | 0/30 [0.000, 0.114] | 5.933 [5.675, 6.192] (30) | not reproduced |
| social_factor=2.55 | door_1.8 | 30 | 1.000 [0.999, 1.000] (30) | 0/30 [0.000, 0.114] | 22.867 [22.594, 23.139] (30) | not reproduced |
| social_factor=2.55 | door_2.4 | 30 | 0.869 [0.817, 0.920] (30) | 0/30 [0.000, 0.114] | 28.967 [28.717, 29.216] (30) | not reproduced |
| social_factor=7.65 | door_0.8 | 30 | 0.122 [0.093, 0.152] (30) | 0/30 [0.000, 0.114] | 3.033 [2.623, 3.443] (30) | not reproduced |
| social_factor=7.65 | door_1.2 | 30 | 0.463 [0.435, 0.491] (30) | 8/30 [0.142, 0.444] | 15.567 [15.262, 15.872] (30) | not reproduced |
| social_factor=7.65 | door_1.8 | 30 | 0.836 [0.817, 0.855] (30) | 30/30 [0.886, 1.000] | 24.400 [24.148, 24.652] (30) | reproduced |
| social_factor=7.65 | door_2.4 | 30 | 0.986 [0.979, 0.993] (30) | 30/30 [0.886, 1.000] | 27.767 [27.533, 28.000] (30) | reproduced |
| social_factor=10.2 | door_0.8 | 30 | 0.082 [0.064, 0.099] (30) | 0/30 [0.000, 0.114] | 4.800 [4.403, 5.197] (30) | not reproduced |
| social_factor=10.2 | door_1.2 | 30 | 0.356 [0.335, 0.378] (30) | 0/30 [0.000, 0.114] | 15.867 [15.503, 16.230] (30) | not reproduced |
| social_factor=10.2 | door_1.8 | 30 | 0.673 [0.651, 0.695] (30) | 30/30 [0.886, 1.000] | 23.600 [23.348, 23.852] (30) | reproduced |
| social_factor=10.2 | door_2.4 | 30 | 0.943 [0.933, 0.953] (30) | 30/30 [0.886, 1.000] | 27.033 [26.804, 27.263] (30) | reproduced |

**Lanes**

| Setting | Geometry | Episodes | overlap lane index | eligible overlap s | Verdict |
| --- | --- | --- | --- | --- | --- |
| social_factor=2.55 | 16x3.5 | 30 | 0.260 [0.215, 0.305] (30) | 13.727 [13.404, 14.049] (30) | not reproduced |
| social_factor=2.55 | 16x5 | 30 | 0.186 [0.152, 0.220] (30) | 11.357 [11.129, 11.584] (30) | not reproduced |
| social_factor=2.55 | 24x3.5 | 30 | 0.259 [0.213, 0.306] (30) | 16.563 [16.177, 16.950] (30) | not reproduced |
| social_factor=2.55 | 24x5 | 30 | 0.273 [0.217, 0.329] (30) | 14.197 [13.861, 14.532] (30) | not reproduced |
| social_factor=7.65 | 16x3.5 | 30 | 0.473 [0.413, 0.533] (30) | 17.340 [16.766, 17.914] (30) | not measurable |
| social_factor=7.65 | 16x5 | 30 | 0.344 [0.279, 0.409] (30) | 15.737 [15.207, 16.267] (30) | not reproduced |
| social_factor=7.65 | 24x3.5 | 30 | 0.398 [0.334, 0.461] (30) | 19.790 [18.858, 20.722] (30) | not reproduced |
| social_factor=7.65 | 24x5 | 30 | 0.340 [0.272, 0.407] (30) | 17.423 [16.976, 17.870] (30) | not reproduced |
| social_factor=10.2 | 16x3.5 | 30 | 0.522 [0.464, 0.579] (30) | 17.843 [17.244, 18.442] (30) | not measurable |
| social_factor=10.2 | 16x5 | 30 | 0.340 [0.284, 0.396] (30) | 17.303 [16.739, 17.867] (30) | not reproduced |
| social_factor=10.2 | 24x3.5 | 30 | 0.461 [0.398, 0.525] (30) | 20.217 [19.467, 20.966] (30) | not measurable |
| social_factor=10.2 | 24x5 | 30 | 0.337 [0.258, 0.416] (30) | 18.313 [17.744, 18.882] (30) | not reproduced |

**Vortex**

| Setting | Geometry | Episodes | persistent coherence | vortex hit | eligible crossing s | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| social_factor=2.55 | orthogonal | 30 | 0.000 [-0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 8.237 [8.033, 8.440] (30) | not reproduced |
| social_factor=7.65 | orthogonal | 30 | 0.002 [-0.000, 0.004] (30) | 0/30 [0.000, 0.114] | 10.627 [10.205, 11.049] (30) | not reproduced |
| social_factor=10.2 | orthogonal | 30 | 0.000 [-0.000, 0.001] (30) | 0/30 [0.000, 0.114] | 11.107 [10.623, 11.590] (30) | not reproduced |

</details>

<details>
<summary>range · 1140 episodes</summary>

Aggregate JSON SHA-256 `ae9af37f2617a2226c858f85180e72cd09d923f9756fe7fcb5fef4e6c1658201`.

**Fundamental**

| Setting | Geometry | Episodes | density m2 | forward speed m s | delta lower m s | delta upper m s | delta weidmann m s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gamma=0.2 | n10 | 10 | 0.162 [0.160, 0.165] (10) | 0.602 [0.602, 0.603] (10) | — (0) | — (0) | -0.738 [-0.738, -0.737] (10) | not measurable |
| gamma=0.2 | n100 | 10 | 1.509 [1.499, 1.518] (10) | 0.590 [0.587, 0.592] (10) | -0.036 [-0.038, -0.034] (10) | -0.309 [-0.314, -0.305] (10) | -0.213 [-0.215, -0.211] (10) | not reproduced |
| gamma=0.2 | n28 | 10 | 0.424 [0.405, 0.443] (10) | 0.621 [0.619, 0.623] (10) | — (0) | — (0) | -0.698 [-0.703, -0.693] (10) | not measurable |
| gamma=0.2 | n46 | 10 | 0.689 [0.673, 0.705] (10) | 0.617 [0.613, 0.620] (10) | — (0) | — (0) | -0.605 [-0.614, -0.595] (10) | not measurable |
| gamma=0.2 | n64 | 10 | 0.974 [0.972, 0.977] (10) | 0.611 [0.610, 0.612] (10) | -0.346 [-0.348, -0.344] (10) | -0.389 [-0.390, -0.388] (10) | -0.461 [-0.463, -0.460] (10) | not reproduced |
| gamma=0.2 | n82 | 10 | 1.244 [1.225, 1.263] (10) | 0.598 [0.595, 0.601] (10) | -0.164 [-0.176, -0.151] (10) | -0.402 [-0.405, -0.399] (10) | -0.332 [-0.342, -0.321] (10) | not reproduced |
| gamma=0.5 | n10 | 10 | 0.158 [0.156, 0.160] (10) | 0.590 [0.586, 0.594] (10) | — (0) | — (0) | -0.750 [-0.754, -0.746] (10) | not measurable |
| gamma=0.5 | n100 | 10 | 1.403 [1.396, 1.410] (10) | 0.513 [0.511, 0.516] (10) | -0.162 [-0.166, -0.158] (10) | -0.468 [-0.474, -0.462] (10) | -0.338 [-0.342, -0.334] (10) | not reproduced |
| gamma=0.5 | n28 | 10 | 0.408 [0.390, 0.425] (10) | 0.580 [0.570, 0.590] (10) | — (0) | — (0) | -0.742 [-0.750, -0.733] (10) | not measurable |
| gamma=0.5 | n46 | 10 | 0.657 [0.642, 0.672] (10) | 0.552 [0.546, 0.558] (10) | — (0) | — (0) | -0.684 [-0.692, -0.676] (10) | not measurable |
| gamma=0.5 | n64 | 10 | 0.919 [0.913, 0.926] (10) | 0.536 [0.530, 0.543] (10) | -0.464 [-0.549, -0.379] (2) | -0.467 [-0.540, -0.394] (2) | -0.566 [-0.573, -0.558] (10) | not measurable |
| gamma=0.5 | n82 | 10 | 1.167 [1.148, 1.186] (10) | 0.524 [0.519, 0.529] (10) | -0.286 [-0.298, -0.275] (10) | -0.476 [-0.481, -0.471] (10) | -0.445 [-0.454, -0.436] (10) | not reproduced |
| gamma=0.7 | n10 | 10 | 0.157 [0.155, 0.159] (10) | 0.602 [0.598, 0.606] (10) | — (0) | — (0) | -0.738 [-0.742, -0.734] (10) | not measurable |
| gamma=0.7 | n100 | 10 | 1.363 [1.354, 1.372] (10) | 0.443 [0.440, 0.447] (10) | -0.252 [-0.255, -0.249] (10) | -0.556 [-0.559, -0.553] (10) | -0.427 [-0.430, -0.425] (10) | not reproduced |
| gamma=0.7 | n28 | 10 | 0.402 [0.388, 0.415] (10) | 0.559 [0.551, 0.567] (10) | — (0) | — (0) | -0.764 [-0.773, -0.756] (10) | not measurable |
| gamma=0.7 | n46 | 10 | 0.654 [0.640, 0.667] (10) | 0.517 [0.511, 0.523] (10) | — (0) | — (0) | -0.720 [-0.727, -0.714] (10) | not measurable |
| gamma=0.7 | n64 | 10 | 0.904 [0.899, 0.909] (10) | 0.488 [0.486, 0.491] (10) | — (0) | — (0) | -0.622 [-0.624, -0.620] (10) | not measurable |
| gamma=0.7 | n82 | 10 | 1.141 [1.128, 1.155] (10) | 0.465 [0.458, 0.473] (10) | -0.362 [-0.373, -0.352] (10) | -0.535 [-0.542, -0.527] (10) | -0.517 [-0.526, -0.509] (10) | not reproduced |

**Head on**

| Setting | Geometry | Episodes | closest center distance m | mean lateral deflection m | fixed overlap | safe avoidance | adapted overlap | adapted safe avoidance | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gamma=0.2 | offset_0.00 | 10 | 0.489 [0.487, 0.490] (10) | 0.271 [0.259, 0.283] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| gamma=0.2 | offset_0.15 | 10 | 0.514 [0.512, 0.515] (10) | 0.233 [0.212, 0.253] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| gamma=0.2 | offset_0.30 | 10 | 0.542 [0.540, 0.544] (10) | 0.205 [0.173, 0.237] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| gamma=0.2 | offset_0.45 | 10 | 0.570 [0.568, 0.572] (10) | 0.189 [0.154, 0.223] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| gamma=0.2 | offset_0.60 | 10 | 0.600 [0.598, 0.603] (10) | 0.171 [0.138, 0.204] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| gamma=0.5 | offset_0.00 | 10 | 0.598 [0.596, 0.599] (10) | 0.301 [0.300, 0.303] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| gamma=0.5 | offset_0.15 | 10 | 0.583 [0.581, 0.584] (10) | 0.368 [0.367, 0.369] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| gamma=0.5 | offset_0.30 | 10 | 0.569 [0.567, 0.570] (10) | 0.436 [0.435, 0.437] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| gamma=0.5 | offset_0.45 | 10 | 0.556 [0.555, 0.557] (10) | 0.505 [0.504, 0.505] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| gamma=0.5 | offset_0.60 | 10 | 0.542 [0.541, 0.543] (10) | 0.573 [0.572, 0.573] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| gamma=0.7 | offset_0.00 | 10 | 0.560 [0.559, 0.561] (10) | 0.283 [0.282, 0.283] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| gamma=0.7 | offset_0.15 | 10 | 0.580 [0.579, 0.582] (10) | 0.220 [0.214, 0.227] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| gamma=0.7 | offset_0.30 | 10 | 0.560 [0.532, 0.589] (10) | 0.327 [0.244, 0.411] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| gamma=0.7 | offset_0.45 | 10 | 0.514 [0.513, 0.515] (10) | 0.485 [0.484, 0.485] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| gamma=0.7 | offset_0.60 | 10 | 0.500 [0.499, 0.501] (10) | 0.553 [0.552, 0.553] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |

**Arching**

| Setting | Geometry | Episodes | curved frame fraction | arch hit | unique exit passes | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| gamma=0.2 | door_0.8 | 30 | 0.000 [-0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 0.000 [0.000, 0.000] (30) | not reproduced |
| gamma=0.2 | door_1.2 | 30 | 0.843 [0.801, 0.886] (30) | 0/30 [0.000, 0.114] | 1.633 [1.287, 1.980] (30) | not reproduced |
| gamma=0.2 | door_1.8 | 30 | 1.000 [1.000, 1.000] (30) | 0/30 [0.000, 0.114] | 22.933 [22.567, 23.299] (30) | not reproduced |
| gamma=0.2 | door_2.4 | 30 | 0.058 [0.038, 0.079] (30) | 0/30 [0.000, 0.114] | 31.867 [31.545, 32.188] (30) | not reproduced |
| gamma=0.5 | door_0.8 | 30 | 0.051 [0.035, 0.068] (30) | 0/30 [0.000, 0.114] | 1.400 [1.081, 1.719] (30) | not reproduced |
| gamma=0.5 | door_1.2 | 30 | 0.396 [0.364, 0.429] (30) | 3/30 [0.035, 0.256] | 13.967 [13.581, 14.353] (30) | not reproduced |
| gamma=0.5 | door_1.8 | 30 | 0.756 [0.730, 0.783] (30) | 30/30 [0.886, 1.000] | 23.033 [22.784, 23.283] (30) | reproduced |
| gamma=0.5 | door_2.4 | 30 | 0.978 [0.968, 0.988] (30) | 30/30 [0.886, 1.000] | 26.633 [26.384, 26.883] (30) | reproduced |
| gamma=0.7 | door_0.8 | 30 | 0.019 [0.009, 0.028] (30) | 0/30 [0.000, 0.114] | 0.733 [0.457, 1.010] (30) | not reproduced |
| gamma=0.7 | door_1.2 | 30 | 0.287 [0.251, 0.324] (30) | 1/30 [0.006, 0.167] | 11.500 [11.075, 11.925] (30) | not reproduced |
| gamma=0.7 | door_1.8 | 30 | 0.697 [0.663, 0.730] (30) | 29/30 [0.833, 0.994] | 20.667 [20.401, 20.932] (30) | reproduced |
| gamma=0.7 | door_2.4 | 30 | 0.905 [0.889, 0.922] (30) | 30/30 [0.886, 1.000] | 23.633 [23.426, 23.841] (30) | reproduced |

**Lanes**

| Setting | Geometry | Episodes | overlap lane index | eligible overlap s | Verdict |
| --- | --- | --- | --- | --- | --- |
| gamma=0.2 | 16x3.5 | 30 | 0.317 [0.240, 0.393] (30) | 10.837 [10.592, 11.082] (30) | not reproduced |
| gamma=0.2 | 16x5 | 30 | 0.318 [0.259, 0.378] (30) | 9.810 [9.447, 10.173] (30) | not reproduced |
| gamma=0.2 | 24x3.5 | 30 | 0.396 [0.305, 0.486] (30) | 13.790 [13.347, 14.233] (30) | not reproduced |
| gamma=0.2 | 24x5 | 30 | 0.444 [0.365, 0.523] (30) | 12.337 [12.033, 12.641] (30) | not measurable |
| gamma=0.5 | 16x3.5 | 30 | 0.388 [0.327, 0.448] (30) | 19.687 [19.056, 20.318] (30) | not reproduced |
| gamma=0.5 | 16x5 | 30 | 0.300 [0.238, 0.362] (30) | 18.417 [17.961, 18.873] (30) | not reproduced |
| gamma=0.5 | 24x3.5 | 30 | 0.370 [0.308, 0.431] (30) | 22.187 [21.532, 22.841] (30) | not reproduced |
| gamma=0.5 | 24x5 | 30 | 0.292 [0.234, 0.350] (30) | 20.273 [19.665, 20.881] (30) | not reproduced |
| gamma=0.7 | 16x3.5 | 30 | 0.304 [0.271, 0.337] (30) | 23.517 [22.888, 24.146] (30) | not reproduced |
| gamma=0.7 | 16x5 | 30 | 0.388 [0.325, 0.452] (30) | 21.857 [21.062, 22.651] (30) | not reproduced |
| gamma=0.7 | 24x3.5 | 30 | 0.317 [0.278, 0.356] (30) | 24.660 [23.975, 25.345] (30) | not reproduced |
| gamma=0.7 | 24x5 | 30 | 0.282 [0.231, 0.333] (30) | 23.593 [22.961, 24.225] (30) | not reproduced |

**Vortex**

| Setting | Geometry | Episodes | persistent coherence | vortex hit | eligible crossing s | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| gamma=0.2 | orthogonal | 30 | 0.000 [-0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 7.367 [7.166, 7.568] (30) | not reproduced |
| gamma=0.5 | orthogonal | 30 | 0.001 [-0.000, 0.001] (30) | 0/30 [0.000, 0.114] | 11.700 [11.359, 12.041] (30) | not reproduced |
| gamma=0.7 | orthogonal | 30 | 0.003 [-0.000, 0.007] (30) | 0/30 [0.000, 0.114] | 12.630 [12.109, 13.151] (30) | not reproduced |

</details>

<details>
<summary>radius · 1140 episodes</summary>

Aggregate JSON SHA-256 `73046f4f7a6fe02f048d940dc07b0f9cdbf97f73e6421c6e36f37e918af417a1`.

**Fundamental**

| Setting | Geometry | Episodes | density m2 | forward speed m s | delta lower m s | delta upper m s | delta weidmann m s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| radius=0.2 | n10 | 10 | 0.160 [0.157, 0.162] (10) | 0.588 [0.586, 0.589] (10) | — (0) | — (0) | -0.752 [-0.754, -0.751] (10) | not measurable |
| radius=0.2 | n100 | 10 | 1.440 [1.433, 1.447] (10) | 0.558 [0.554, 0.561] (10) | -0.100 [-0.102, -0.097] (10) | -0.393 [-0.397, -0.390] (10) | -0.276 [-0.279, -0.274] (10) | not reproduced |
| radius=0.2 | n28 | 10 | 0.414 [0.396, 0.431] (10) | 0.601 [0.597, 0.605] (10) | — (0) | — (0) | -0.720 [-0.726, -0.715] (10) | not measurable |
| radius=0.2 | n46 | 10 | 0.671 [0.653, 0.688] (10) | 0.580 [0.575, 0.586] (10) | — (0) | — (0) | -0.649 [-0.656, -0.643] (10) | not measurable |
| radius=0.2 | n64 | 10 | 0.943 [0.938, 0.949] (10) | 0.568 [0.565, 0.572] (10) | -0.416 [-0.423, -0.409] (10) | -0.432 [-0.435, -0.428] (10) | -0.520 [-0.526, -0.515] (10) | not reproduced |
| radius=0.2 | n82 | 10 | 1.197 [1.175, 1.220] (10) | 0.561 [0.556, 0.567] (10) | -0.230 [-0.244, -0.215] (10) | -0.439 [-0.444, -0.433] (10) | -0.392 [-0.404, -0.380] (10) | not reproduced |
| radius=0.25 | n10 | 10 | 0.160 [0.157, 0.162] (10) | 0.588 [0.586, 0.589] (10) | — (0) | — (0) | -0.752 [-0.754, -0.751] (10) | not measurable |
| radius=0.25 | n100 | 10 | 1.440 [1.433, 1.447] (10) | 0.558 [0.554, 0.561] (10) | -0.100 [-0.102, -0.097] (10) | -0.393 [-0.397, -0.390] (10) | -0.276 [-0.279, -0.274] (10) | not reproduced |
| radius=0.25 | n28 | 10 | 0.414 [0.396, 0.431] (10) | 0.601 [0.597, 0.605] (10) | — (0) | — (0) | -0.720 [-0.726, -0.715] (10) | not measurable |
| radius=0.25 | n46 | 10 | 0.671 [0.653, 0.688] (10) | 0.580 [0.575, 0.586] (10) | — (0) | — (0) | -0.649 [-0.656, -0.643] (10) | not measurable |
| radius=0.25 | n64 | 10 | 0.943 [0.938, 0.949] (10) | 0.568 [0.565, 0.572] (10) | -0.416 [-0.423, -0.409] (10) | -0.432 [-0.435, -0.428] (10) | -0.520 [-0.526, -0.515] (10) | not reproduced |
| radius=0.25 | n82 | 10 | 1.197 [1.175, 1.220] (10) | 0.561 [0.556, 0.567] (10) | -0.230 [-0.244, -0.215] (10) | -0.439 [-0.444, -0.433] (10) | -0.392 [-0.404, -0.380] (10) | not reproduced |
| radius=0.3 | n10 | 10 | 0.160 [0.157, 0.162] (10) | 0.588 [0.586, 0.589] (10) | — (0) | — (0) | -0.752 [-0.754, -0.751] (10) | not measurable |
| radius=0.3 | n100 | 10 | 1.440 [1.433, 1.447] (10) | 0.558 [0.554, 0.561] (10) | -0.100 [-0.102, -0.097] (10) | -0.393 [-0.397, -0.390] (10) | -0.276 [-0.279, -0.274] (10) | not reproduced |
| radius=0.3 | n28 | 10 | 0.414 [0.396, 0.431] (10) | 0.601 [0.597, 0.605] (10) | — (0) | — (0) | -0.720 [-0.726, -0.715] (10) | not measurable |
| radius=0.3 | n46 | 10 | 0.671 [0.653, 0.688] (10) | 0.580 [0.575, 0.586] (10) | — (0) | — (0) | -0.649 [-0.656, -0.643] (10) | not measurable |
| radius=0.3 | n64 | 10 | 0.943 [0.938, 0.949] (10) | 0.568 [0.565, 0.572] (10) | -0.416 [-0.423, -0.409] (10) | -0.432 [-0.435, -0.428] (10) | -0.520 [-0.526, -0.515] (10) | not reproduced |
| radius=0.3 | n82 | 10 | 1.197 [1.175, 1.220] (10) | 0.561 [0.556, 0.567] (10) | -0.230 [-0.244, -0.215] (10) | -0.439 [-0.444, -0.433] (10) | -0.392 [-0.404, -0.380] (10) | not reproduced |

**Head on**

| Setting | Geometry | Episodes | closest center distance m | mean lateral deflection m | fixed overlap | safe avoidance | adapted overlap | adapted safe avoidance | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| radius=0.2 | offset_0.00 | 10 | 0.610 [0.608, 0.612] (10) | 0.309 [0.303, 0.314] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not reproduced / reproduced (adapted radius) |
| radius=0.2 | offset_0.15 | 10 | 0.595 [0.594, 0.596] (10) | 0.372 [0.372, 0.373] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not reproduced / reproduced (adapted radius) |
| radius=0.2 | offset_0.30 | 10 | 0.584 [0.582, 0.587] (10) | 0.442 [0.441, 0.443] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not reproduced / reproduced (adapted radius) |
| radius=0.2 | offset_0.45 | 10 | 0.573 [0.570, 0.575] (10) | 0.511 [0.510, 0.512] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not reproduced / reproduced (adapted radius) |
| radius=0.2 | offset_0.60 | 10 | 0.558 [0.557, 0.560] (10) | 0.579 [0.578, 0.580] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not reproduced / reproduced (adapted radius) |
| radius=0.25 | offset_0.00 | 10 | 0.610 [0.608, 0.612] (10) | 0.309 [0.303, 0.314] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not reproduced / reproduced (adapted radius) |
| radius=0.25 | offset_0.15 | 10 | 0.595 [0.594, 0.596] (10) | 0.372 [0.372, 0.373] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not reproduced / reproduced (adapted radius) |
| radius=0.25 | offset_0.30 | 10 | 0.584 [0.582, 0.587] (10) | 0.442 [0.441, 0.443] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not reproduced / reproduced (adapted radius) |
| radius=0.25 | offset_0.45 | 10 | 0.573 [0.570, 0.575] (10) | 0.511 [0.510, 0.512] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not reproduced / reproduced (adapted radius) |
| radius=0.25 | offset_0.60 | 10 | 0.558 [0.557, 0.560] (10) | 0.579 [0.578, 0.580] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not reproduced / reproduced (adapted radius) |
| radius=0.3 | offset_0.00 | 10 | 0.610 [0.608, 0.612] (10) | 0.309 [0.303, 0.314] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | not reproduced / reproduced (adapted radius) |
| radius=0.3 | offset_0.15 | 10 | 0.595 [0.594, 0.596] (10) | 0.372 [0.372, 0.373] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced / not reproduced (adapted radius) |
| radius=0.3 | offset_0.30 | 10 | 0.584 [0.582, 0.587] (10) | 0.442 [0.441, 0.443] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced / not reproduced (adapted radius) |
| radius=0.3 | offset_0.45 | 10 | 0.573 [0.570, 0.575] (10) | 0.511 [0.510, 0.512] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced / not reproduced (adapted radius) |
| radius=0.3 | offset_0.60 | 10 | 0.558 [0.557, 0.560] (10) | 0.579 [0.578, 0.580] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced / not reproduced (adapted radius) |

**Arching**

| Setting | Geometry | Episodes | curved frame fraction | arch hit | unique exit passes | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| radius=0.2 | door_0.8 | 30 | 0.056 [0.032, 0.080] (30) | 0/30 [0.000, 0.114] | 0.400 [0.190, 0.610] (30) | not reproduced |
| radius=0.2 | door_1.2 | 30 | 0.535 [0.508, 0.562] (30) | 21/30 [0.521, 0.833] | 13.200 [12.869, 13.531] (30) | reproduced |
| radius=0.2 | door_1.8 | 30 | 0.947 [0.931, 0.963] (30) | 26/30 [0.703, 0.947] | 23.800 [23.499, 24.101] (30) | reproduced |
| radius=0.2 | door_2.4 | 30 | 1.000 [1.000, 1.000] (30) | 29/30 [0.833, 0.994] | 28.700 [28.438, 28.962] (30) | reproduced |
| radius=0.25 | door_0.8 | 30 | 0.056 [0.032, 0.080] (30) | 0/30 [0.000, 0.114] | 0.400 [0.190, 0.610] (30) | not reproduced |
| radius=0.25 | door_1.2 | 30 | 0.535 [0.508, 0.562] (30) | 21/30 [0.521, 0.833] | 13.200 [12.869, 13.531] (30) | reproduced |
| radius=0.25 | door_1.8 | 30 | 0.947 [0.931, 0.963] (30) | 26/30 [0.703, 0.947] | 23.800 [23.499, 24.101] (30) | reproduced |
| radius=0.25 | door_2.4 | 30 | 1.000 [1.000, 1.000] (30) | 29/30 [0.833, 0.994] | 28.700 [28.438, 28.962] (30) | reproduced |
| radius=0.3 | door_0.8 | 30 | 0.056 [0.032, 0.080] (30) | 0/30 [0.000, 0.114] | 0.400 [0.190, 0.610] (30) | not reproduced |
| radius=0.3 | door_1.2 | 30 | 0.535 [0.508, 0.562] (30) | 21/30 [0.521, 0.833] | 13.200 [12.869, 13.531] (30) | reproduced |
| radius=0.3 | door_1.8 | 30 | 0.947 [0.931, 0.963] (30) | 26/30 [0.703, 0.947] | 23.800 [23.499, 24.101] (30) | reproduced |
| radius=0.3 | door_2.4 | 30 | 1.000 [1.000, 1.000] (30) | 29/30 [0.833, 0.994] | 28.700 [28.438, 28.962] (30) | reproduced |

**Lanes**

| Setting | Geometry | Episodes | overlap lane index | eligible overlap s | Verdict |
| --- | --- | --- | --- | --- | --- |
| radius=0.2 | 16x3.5 | 30 | 0.396 [0.334, 0.458] (30) | 16.370 [15.859, 16.881] (30) | not reproduced |
| radius=0.2 | 16x5 | 30 | 0.209 [0.178, 0.241] (30) | 14.100 [13.717, 14.483] (30) | not reproduced |
| radius=0.2 | 24x3.5 | 30 | 0.374 [0.307, 0.440] (30) | 18.677 [18.113, 19.240] (30) | not reproduced |
| radius=0.2 | 24x5 | 30 | 0.278 [0.224, 0.332] (30) | 16.013 [15.594, 16.432] (30) | not reproduced |
| radius=0.25 | 16x3.5 | 30 | 0.396 [0.334, 0.458] (30) | 16.370 [15.859, 16.881] (30) | not reproduced |
| radius=0.25 | 16x5 | 30 | 0.209 [0.178, 0.241] (30) | 14.100 [13.717, 14.483] (30) | not reproduced |
| radius=0.25 | 24x3.5 | 30 | 0.374 [0.307, 0.440] (30) | 18.677 [18.113, 19.240] (30) | not reproduced |
| radius=0.25 | 24x5 | 30 | 0.278 [0.224, 0.332] (30) | 16.013 [15.594, 16.432] (30) | not reproduced |
| radius=0.3 | 16x3.5 | 30 | 0.396 [0.334, 0.458] (30) | 16.370 [15.859, 16.881] (30) | not reproduced |
| radius=0.3 | 16x5 | 30 | 0.209 [0.178, 0.241] (30) | 14.100 [13.717, 14.483] (30) | not reproduced |
| radius=0.3 | 24x3.5 | 30 | 0.374 [0.307, 0.440] (30) | 18.677 [18.113, 19.240] (30) | not reproduced |
| radius=0.3 | 24x5 | 30 | 0.278 [0.224, 0.332] (30) | 16.013 [15.594, 16.432] (30) | not reproduced |

**Vortex**

| Setting | Geometry | Episodes | persistent coherence | vortex hit | eligible crossing s | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| radius=0.2 | orthogonal | 30 | 0.000 [-0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 9.717 [9.431, 10.002] (30) | not reproduced |
| radius=0.25 | orthogonal | 30 | 0.000 [-0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 9.717 [9.431, 10.002] (30) | not reproduced |
| radius=0.3 | orthogonal | 30 | 0.000 [-0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 9.717 [9.431, 10.002] (30) | not reproduced |

</details>

<details>
<summary>anisotropy · 1520 episodes</summary>

Aggregate JSON SHA-256 `6cdc6141163dbff343ca3a55f62b8fd2369f088fc14035f35eacd7ef564bb227`.

**Fundamental**

| Setting | Geometry | Episodes | density m2 | forward speed m s | delta lower m s | delta upper m s | delta weidmann m s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kernel=wrapped_v2 | n10 | 10 | 0.160 [0.158, 0.162] (10) | 0.587 [0.586, 0.589] (10) | — (0) | — (0) | -0.753 [-0.754, -0.751] (10) | not measurable |
| kernel=wrapped_v2 | n100 | 10 | 1.425 [1.418, 1.431] (10) | 0.511 [0.509, 0.514] (10) | -0.154 [-0.156, -0.151] (10) | -0.452 [-0.457, -0.448] (10) | -0.330 [-0.333, -0.327] (10) | not reproduced |
| kernel=wrapped_v2 | n28 | 10 | 0.415 [0.397, 0.432] (10) | 0.582 [0.578, 0.585] (10) | — (0) | — (0) | -0.739 [-0.743, -0.734] (10) | not measurable |
| kernel=wrapped_v2 | n46 | 10 | 0.668 [0.655, 0.682] (10) | 0.559 [0.555, 0.563] (10) | — (0) | — (0) | -0.672 [-0.679, -0.665] (10) | not measurable |
| kernel=wrapped_v2 | n64 | 10 | 0.935 [0.931, 0.939] (10) | 0.539 [0.535, 0.543] (10) | -0.453 [-0.459, -0.447] (9) | -0.462 [-0.465, -0.459] (9) | -0.554 [-0.558, -0.550] (10) | not measurable |
| kernel=wrapped_v2 | n82 | 10 | 1.194 [1.178, 1.210] (10) | 0.521 [0.517, 0.526] (10) | -0.272 [-0.283, -0.261] (10) | -0.479 [-0.483, -0.474] (10) | -0.434 [-0.444, -0.425] (10) | not reproduced |
| angular_n=1 | n10 | 10 | 0.159 [0.157, 0.162] (10) | 0.590 [0.587, 0.592] (10) | — (0) | — (0) | -0.750 [-0.753, -0.748] (10) | not measurable |
| angular_n=1 | n100 | 10 | 1.430 [1.424, 1.436] (10) | 0.540 [0.537, 0.544] (10) | -0.122 [-0.126, -0.118] (10) | -0.419 [-0.424, -0.413] (10) | -0.298 [-0.302, -0.294] (10) | not reproduced |
| angular_n=1 | n28 | 10 | 0.413 [0.397, 0.430] (10) | 0.600 [0.597, 0.604] (10) | — (0) | — (0) | -0.721 [-0.725, -0.716] (10) | not measurable |
| angular_n=1 | n46 | 10 | 0.674 [0.657, 0.691] (10) | 0.568 [0.562, 0.574] (10) | — (0) | — (0) | -0.660 [-0.670, -0.650] (10) | not measurable |
| angular_n=1 | n64 | 10 | 0.942 [0.934, 0.949] (10) | 0.554 [0.545, 0.564] (10) | -0.432 [-0.441, -0.423] (10) | -0.446 [-0.455, -0.436] (10) | -0.535 [-0.544, -0.527] (10) | not reproduced |
| angular_n=1 | n82 | 10 | 1.190 [1.168, 1.213] (10) | 0.549 [0.541, 0.556] (10) | -0.247 [-0.261, -0.233] (10) | -0.451 [-0.459, -0.444] (10) | -0.409 [-0.420, -0.397] (10) | not reproduced |
| angular_n=4 | n10 | 10 | 0.161 [0.158, 0.163] (10) | 0.587 [0.586, 0.588] (10) | — (0) | — (0) | -0.753 [-0.754, -0.752] (10) | not measurable |
| angular_n=4 | n100 | 10 | 1.449 [1.443, 1.454] (10) | 0.573 [0.572, 0.574] (10) | -0.080 [-0.083, -0.077] (10) | -0.371 [-0.376, -0.366] (10) | -0.257 [-0.260, -0.254] (10) | not reproduced |
| angular_n=4 | n28 | 10 | 0.415 [0.398, 0.432] (10) | 0.603 [0.598, 0.607] (10) | — (0) | — (0) | -0.718 [-0.724, -0.712] (10) | not measurable |
| angular_n=4 | n46 | 10 | 0.674 [0.657, 0.690] (10) | 0.588 [0.584, 0.593] (10) | — (0) | — (0) | -0.640 [-0.649, -0.631] (10) | not measurable |
| angular_n=4 | n64 | 10 | 0.944 [0.940, 0.948] (10) | 0.579 [0.574, 0.583] (10) | -0.405 [-0.412, -0.398] (10) | -0.421 [-0.426, -0.417] (10) | -0.510 [-0.515, -0.504] (10) | not reproduced |
| angular_n=4 | n82 | 10 | 1.204 [1.186, 1.222] (10) | 0.571 [0.567, 0.574] (10) | -0.216 [-0.228, -0.204] (10) | -0.429 [-0.433, -0.426] (10) | -0.379 [-0.390, -0.369] (10) | not reproduced |
| relative_velocity_weight=1.0 | n10 | 10 | 0.161 [0.158, 0.163] (10) | 0.576 [0.575, 0.578] (10) | — (0) | — (0) | -0.764 [-0.765, -0.762] (10) | not measurable |
| relative_velocity_weight=1.0 | n100 | 10 | 1.474 [1.461, 1.487] (10) | 0.511 [0.504, 0.518] (10) | -0.131 [-0.136, -0.126] (10) | -0.414 [-0.422, -0.407] (10) | -0.308 [-0.313, -0.303] (10) | not reproduced |
| relative_velocity_weight=1.0 | n28 | 10 | 0.420 [0.402, 0.438] (10) | 0.585 [0.581, 0.588] (10) | — (0) | — (0) | -0.735 [-0.739, -0.730] (10) | not measurable |
| relative_velocity_weight=1.0 | n46 | 10 | 0.685 [0.668, 0.702] (10) | 0.549 [0.543, 0.554] (10) | — (0) | — (0) | -0.674 [-0.681, -0.667] (10) | not measurable |
| relative_velocity_weight=1.0 | n64 | 10 | 0.954 [0.949, 0.959] (10) | 0.533 [0.529, 0.538] (10) | -0.442 [-0.447, -0.436] (10) | -0.467 [-0.471, -0.462] (10) | -0.550 [-0.555, -0.545] (10) | not reproduced |
| relative_velocity_weight=1.0 | n82 | 10 | 1.225 [1.208, 1.242] (10) | 0.517 [0.511, 0.523] (10) | -0.257 [-0.268, -0.246] (10) | -0.483 [-0.489, -0.477] (10) | -0.423 [-0.432, -0.413] (10) | not reproduced |

**Head on**

| Setting | Geometry | Episodes | closest center distance m | mean lateral deflection m | fixed overlap | safe avoidance | adapted overlap | adapted safe avoidance | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kernel=wrapped_v2 | offset_0.00 | 10 | 0.753 [0.753, 0.753] (10) | 0.378 [0.378, 0.378] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| kernel=wrapped_v2 | offset_0.15 | 10 | 0.738 [0.737, 0.738] (10) | 0.445 [0.445, 0.445] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| kernel=wrapped_v2 | offset_0.30 | 10 | 0.723 [0.723, 0.723] (10) | 0.512 [0.512, 0.513] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| kernel=wrapped_v2 | offset_0.45 | 10 | 0.708 [0.708, 0.708] (10) | 0.580 [0.580, 0.580] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| kernel=wrapped_v2 | offset_0.60 | 10 | 0.694 [0.694, 0.695] (10) | 0.648 [0.648, 0.648] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| angular_n=1 | offset_0.00 | 10 | 0.814 [0.813, 0.816] (10) | 0.426 [0.420, 0.431] (10) | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | reproduced |
| angular_n=1 | offset_0.15 | 10 | 0.798 [0.797, 0.800] (10) | 0.490 [0.488, 0.492] (10) | 8/10 [0.490, 0.943] | 2/10 [0.057, 0.510] | 8/10 [0.490, 0.943] | 2/10 [0.057, 0.510] | not measurable |
| angular_n=1 | offset_0.30 | 10 | 0.783 [0.781, 0.784] (10) | 0.557 [0.556, 0.558] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| angular_n=1 | offset_0.45 | 10 | 0.769 [0.768, 0.771] (10) | 0.625 [0.624, 0.627] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| angular_n=1 | offset_0.60 | 10 | 0.752 [0.750, 0.755] (10) | 0.692 [0.691, 0.694] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| angular_n=4 | offset_0.00 | 10 | 0.461 [0.459, 0.464] (10) | 0.231 [0.230, 0.232] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| angular_n=4 | offset_0.15 | 10 | 0.453 [0.451, 0.454] (10) | 0.302 [0.301, 0.303] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| angular_n=4 | offset_0.30 | 10 | 0.442 [0.441, 0.444] (10) | 0.372 [0.371, 0.372] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| angular_n=4 | offset_0.45 | 10 | 0.431 [0.430, 0.433] (10) | 0.441 [0.440, 0.442] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| angular_n=4 | offset_0.60 | 10 | 0.424 [0.421, 0.427] (10) | 0.512 [0.511, 0.514] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| relative_velocity_weight=1.0 | offset_0.00 | 10 | 0.682 [0.676, 0.687] (10) | 0.380 [0.377, 0.383] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| relative_velocity_weight=1.0 | offset_0.15 | 10 | 0.727 [0.724, 0.731] (10) | 0.322 [0.321, 0.324] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| relative_velocity_weight=1.0 | offset_0.30 | 10 | 0.777 [0.772, 0.781] (10) | 0.265 [0.263, 0.267] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| relative_velocity_weight=1.0 | offset_0.45 | 10 | 0.839 [0.836, 0.843] (10) | 0.214 [0.213, 0.215] (10) | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | reproduced |
| relative_velocity_weight=1.0 | offset_0.60 | 10 | 0.876 [0.875, 0.878] (10) | 0.154 [0.153, 0.154] (10) | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | reproduced |

**Arching**

| Setting | Geometry | Episodes | curved frame fraction | arch hit | unique exit passes | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| kernel=wrapped_v2 | door_0.8 | 30 | 0.017 [0.007, 0.028] (30) | 0/30 [0.000, 0.114] | 0.000 [0.000, 0.000] (30) | not reproduced |
| kernel=wrapped_v2 | door_1.2 | 30 | 0.569 [0.534, 0.604] (30) | 21/30 [0.521, 0.833] | 8.433 [8.098, 8.769] (30) | reproduced |
| kernel=wrapped_v2 | door_1.8 | 30 | 0.891 [0.867, 0.914] (30) | 25/30 [0.664, 0.927] | 17.233 [16.944, 17.522] (30) | reproduced |
| kernel=wrapped_v2 | door_2.4 | 30 | 0.997 [0.995, 0.999] (30) | 29/30 [0.833, 0.994] | 21.400 [21.112, 21.688] (30) | reproduced |
| angular_n=1 | door_0.8 | 30 | 0.064 [0.045, 0.084] (30) | 0/30 [0.000, 0.114] | 2.433 [2.071, 2.796] (30) | not reproduced |
| angular_n=1 | door_1.2 | 30 | 0.447 [0.413, 0.482] (30) | 7/30 [0.118, 0.409] | 15.000 [14.510, 15.490] (30) | not reproduced |
| angular_n=1 | door_1.8 | 30 | 0.931 [0.911, 0.950] (30) | 29/30 [0.833, 0.994] | 25.467 [25.117, 25.817] (30) | reproduced |
| angular_n=1 | door_2.4 | 30 | 0.988 [0.972, 1.004] (30) | 30/30 [0.886, 1.000] | 30.500 [30.136, 30.864] (30) | reproduced |
| angular_n=4 | door_0.8 | 30 | 0.015 [-0.007, 0.038] (30) | 0/30 [0.000, 0.114] | 0.000 [0.000, 0.000] (30) | not reproduced |
| angular_n=4 | door_1.2 | 30 | 0.537 [0.517, 0.556] (30) | 23/30 [0.591, 0.882] | 10.733 [10.475, 10.992] (30) | reproduced |
| angular_n=4 | door_1.8 | 30 | 0.947 [0.935, 0.959] (30) | 28/30 [0.787, 0.982] | 21.400 [21.190, 21.610] (30) | reproduced |
| angular_n=4 | door_2.4 | 30 | 1.000 [0.999, 1.000] (30) | 20/30 [0.488, 0.808] | 25.300 [25.100, 25.500] (30) | not measurable |
| relative_velocity_weight=1.0 | door_0.8 | 30 | 0.034 [0.014, 0.054] (30) | 0/30 [0.000, 0.114] | 0.033 [-0.035, 0.102] (30) | not reproduced |
| relative_velocity_weight=1.0 | door_1.2 | 30 | 0.531 [0.490, 0.571] (30) | 19/30 [0.455, 0.781] | 12.233 [11.845, 12.622] (30) | not measurable |
| relative_velocity_weight=1.0 | door_1.8 | 30 | 0.932 [0.910, 0.954] (30) | 15/30 [0.332, 0.668] | 23.300 [22.988, 23.612] (30) | not measurable |
| relative_velocity_weight=1.0 | door_2.4 | 30 | 0.999 [0.998, 1.001] (30) | 29/30 [0.833, 0.994] | 29.867 [29.517, 30.217] (30) | reproduced |

**Lanes**

| Setting | Geometry | Episodes | overlap lane index | eligible overlap s | Verdict |
| --- | --- | --- | --- | --- | --- |
| kernel=wrapped_v2 | 16x3.5 | 30 | 0.461 [0.403, 0.520] (30) | 17.813 [17.016, 18.610] (30) | not measurable |
| kernel=wrapped_v2 | 16x5 | 30 | 0.306 [0.242, 0.369] (30) | 14.320 [13.910, 14.730] (30) | not reproduced |
| kernel=wrapped_v2 | 24x3.5 | 30 | 0.409 [0.338, 0.479] (30) | 19.790 [18.865, 20.715] (30) | not reproduced |
| kernel=wrapped_v2 | 24x5 | 30 | 0.319 [0.243, 0.396] (30) | 16.407 [15.982, 16.831] (30) | not reproduced |
| angular_n=1 | 16x3.5 | 30 | 0.438 [0.365, 0.512] (30) | 12.503 [12.118, 12.889] (30) | not measurable |
| angular_n=1 | 16x5 | 30 | 0.337 [0.270, 0.405] (30) | 11.003 [10.715, 11.292] (30) | not reproduced |
| angular_n=1 | 24x3.5 | 30 | 0.376 [0.297, 0.456] (30) | 14.827 [14.457, 15.197] (30) | not reproduced |
| angular_n=1 | 24x5 | 30 | 0.417 [0.342, 0.493] (30) | 13.433 [13.097, 13.769] (30) | not reproduced |
| angular_n=4 | 16x3.5 | 30 | 0.490 [0.442, 0.538] (30) | 21.847 [21.147, 22.546] (30) | not measurable |
| angular_n=4 | 16x5 | 30 | 0.304 [0.250, 0.359] (30) | 20.603 [20.115, 21.092] (30) | not reproduced |
| angular_n=4 | 24x3.5 | 30 | 0.425 [0.378, 0.471] (30) | 24.503 [23.438, 25.569] (30) | not reproduced |
| angular_n=4 | 24x5 | 30 | 0.257 [0.206, 0.307] (30) | 22.483 [21.783, 23.184] (30) | not reproduced |
| relative_velocity_weight=1.0 | 16x3.5 | 30 | 0.351 [0.300, 0.402] (30) | 14.500 [14.008, 14.992] (30) | not reproduced |
| relative_velocity_weight=1.0 | 16x5 | 30 | 0.233 [0.185, 0.281] (30) | 12.107 [11.847, 12.366] (30) | not reproduced |
| relative_velocity_weight=1.0 | 24x3.5 | 30 | 0.381 [0.314, 0.449] (30) | 16.700 [16.337, 17.063] (30) | not reproduced |
| relative_velocity_weight=1.0 | 24x5 | 30 | 0.322 [0.261, 0.383] (30) | 14.777 [14.444, 15.109] (30) | not reproduced |

**Vortex**

| Setting | Geometry | Episodes | persistent coherence | vortex hit | eligible crossing s | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| kernel=wrapped_v2 | orthogonal | 30 | 0.001 [-0.000, 0.003] (30) | 0/30 [0.000, 0.114] | 10.727 [10.517, 10.936] (30) | not reproduced |
| angular_n=1 | orthogonal | 30 | 0.005 [0.001, 0.009] (30) | 0/30 [0.000, 0.114] | 9.140 [8.729, 9.551] (30) | not reproduced |
| angular_n=4 | orthogonal | 30 | 0.000 [0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 10.303 [10.028, 10.578] (30) | not reproduced |
| relative_velocity_weight=1.0 | orthogonal | 30 | 0.000 [-0.000, 0.001] (30) | 0/30 [0.000, 0.114] | 9.503 [9.166, 9.841] (30) | not reproduced |

</details>

<details>
<summary>wall · 1520 episodes</summary>

Aggregate JSON SHA-256 `b57edb5924b74555962a6adc12f54373f581b7880901da24954bfe986f751802`.

**Fundamental**

| Setting | Geometry | Episodes | density m2 | forward speed m s | delta lower m s | delta upper m s | delta weidmann m s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wall_factor=5.0 | n10 | 10 | 0.163 [0.160, 0.165] (10) | 0.593 [0.592, 0.594] (10) | — (0) | — (0) | -0.747 [-0.748, -0.746] (10) | not measurable |
| wall_factor=5.0 | n100 | 10 | 1.452 [1.446, 1.459] (10) | 0.564 [0.561, 0.568] (10) | -0.087 [-0.092, -0.082] (10) | -0.377 [-0.383, -0.371] (10) | -0.264 [-0.269, -0.259] (10) | not reproduced |
| wall_factor=5.0 | n28 | 10 | 0.418 [0.399, 0.437] (10) | 0.592 [0.588, 0.596] (10) | — (0) | — (0) | -0.728 [-0.733, -0.722] (10) | not measurable |
| wall_factor=5.0 | n46 | 10 | 0.671 [0.655, 0.687] (10) | 0.588 [0.584, 0.591] (10) | — (0) | — (0) | -0.642 [-0.650, -0.634] (10) | not measurable |
| wall_factor=5.0 | n64 | 10 | 0.949 [0.944, 0.955] (10) | 0.574 [0.569, 0.579] (10) | -0.405 [-0.411, -0.400] (10) | -0.426 [-0.431, -0.421] (10) | -0.512 [-0.516, -0.507] (10) | not reproduced |
| wall_factor=5.0 | n82 | 10 | 1.216 [1.198, 1.234] (10) | 0.562 [0.557, 0.567] (10) | -0.217 [-0.229, -0.206] (10) | -0.438 [-0.443, -0.433] (10) | -0.382 [-0.392, -0.372] (10) | not reproduced |
| wall_factor=20.0 | n10 | 10 | 0.155 [0.152, 0.159] (10) | 0.610 [0.606, 0.613] (10) | — (0) | — (0) | -0.730 [-0.734, -0.727] (10) | not measurable |
| wall_factor=20.0 | n100 | 10 | 1.431 [1.422, 1.440] (10) | 0.549 [0.547, 0.551] (10) | -0.113 [-0.116, -0.109] (10) | -0.410 [-0.416, -0.403] (10) | -0.289 [-0.293, -0.286] (10) | not reproduced |
| wall_factor=20.0 | n28 | 10 | 0.414 [0.397, 0.432] (10) | 0.612 [0.609, 0.615] (10) | — (0) | — (0) | -0.709 [-0.712, -0.705] (10) | not measurable |
| wall_factor=20.0 | n46 | 10 | 0.675 [0.660, 0.691] (10) | 0.573 [0.568, 0.577] (10) | — (0) | — (0) | -0.655 [-0.661, -0.649] (10) | not measurable |
| wall_factor=20.0 | n64 | 10 | 0.935 [0.926, 0.944] (10) | 0.570 [0.568, 0.573] (10) | -0.415 [-0.419, -0.410] (6) | -0.431 [-0.432, -0.429] (6) | -0.523 [-0.527, -0.519] (10) | not measurable |
| wall_factor=20.0 | n82 | 10 | 1.192 [1.174, 1.210] (10) | 0.556 [0.553, 0.559] (10) | -0.238 [-0.250, -0.227] (10) | -0.444 [-0.447, -0.441] (10) | -0.401 [-0.410, -0.391] (10) | not reproduced |
| wall_law=surface_distance_unit_normal_v2 | n10 | 10 | 0.157 [0.154, 0.160] (10) | 0.602 [0.599, 0.605] (10) | — (0) | — (0) | -0.738 [-0.741, -0.735] (10) | not measurable |
| wall_law=surface_distance_unit_normal_v2 | n100 | 10 | 1.431 [1.423, 1.439] (10) | 0.556 [0.552, 0.559] (10) | -0.106 [-0.111, -0.101] (10) | -0.403 [-0.410, -0.396] (10) | -0.283 [-0.287, -0.278] (10) | not reproduced |
| wall_law=surface_distance_unit_normal_v2 | n28 | 10 | 0.415 [0.397, 0.433] (10) | 0.606 [0.604, 0.609] (10) | — (0) | — (0) | -0.714 [-0.718, -0.710] (10) | not measurable |
| wall_law=surface_distance_unit_normal_v2 | n46 | 10 | 0.671 [0.653, 0.689] (10) | 0.577 [0.570, 0.583] (10) | — (0) | — (0) | -0.653 [-0.660, -0.646] (10) | not measurable |
| wall_law=surface_distance_unit_normal_v2 | n64 | 10 | 0.940 [0.933, 0.948] (10) | 0.570 [0.566, 0.574] (10) | -0.416 [-0.421, -0.411] (9) | -0.431 [-0.435, -0.427] (9) | -0.520 [-0.524, -0.517] (10) | not measurable |
| wall_law=surface_distance_unit_normal_v2 | n82 | 10 | 1.199 [1.179, 1.218] (10) | 0.560 [0.557, 0.564] (10) | -0.229 [-0.241, -0.218] (10) | -0.440 [-0.443, -0.436] (10) | -0.392 [-0.402, -0.383] (10) | not reproduced |
| wall_law=body_edge_exponential_v3 | n10 | 10 | 0.165 [0.160, 0.170] (10) | 0.650 [0.650, 0.650] (10) | — (0) | — (0) | -0.690 [-0.690, -0.690] (10) | not measurable |
| wall_law=body_edge_exponential_v3 | n100 | 10 | 1.472 [1.465, 1.479] (10) | 0.575 [0.573, 0.577] (10) | -0.068 [-0.071, -0.065] (10) | -0.352 [-0.356, -0.347] (10) | -0.245 [-0.248, -0.242] (10) | not reproduced |
| wall_law=body_edge_exponential_v3 | n28 | 10 | 0.425 [0.408, 0.443] (10) | 0.634 [0.633, 0.636] (10) | — (0) | — (0) | -0.684 [-0.688, -0.681] (10) | not measurable |
| wall_law=body_edge_exponential_v3 | n46 | 10 | 0.684 [0.667, 0.701] (10) | 0.610 [0.606, 0.614] (10) | — (0) | — (0) | -0.613 [-0.621, -0.606] (10) | not measurable |
| wall_law=body_edge_exponential_v3 | n64 | 10 | 0.957 [0.952, 0.962] (10) | 0.590 [0.586, 0.595] (10) | -0.382 [-0.388, -0.376] (10) | -0.410 [-0.414, -0.405] (10) | -0.491 [-0.496, -0.486] (10) | not reproduced |
| wall_law=body_edge_exponential_v3 | n82 | 10 | 1.225 [1.203, 1.246] (10) | 0.578 [0.575, 0.581] (10) | -0.196 [-0.209, -0.183] (10) | -0.422 [-0.425, -0.419] (10) | -0.361 [-0.372, -0.351] (10) | not reproduced |

**Head on**

| Setting | Geometry | Episodes | closest center distance m | mean lateral deflection m | fixed overlap | safe avoidance | adapted overlap | adapted safe avoidance | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wall_factor=5.0 | offset_0.00 | 10 | 0.649 [0.648, 0.651] (10) | 0.327 [0.324, 0.330] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| wall_factor=5.0 | offset_0.15 | 10 | 0.693 [0.691, 0.695] (10) | 0.278 [0.269, 0.286] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| wall_factor=5.0 | offset_0.30 | 10 | 0.738 [0.736, 0.741] (10) | 0.239 [0.227, 0.252] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| wall_factor=5.0 | offset_0.45 | 10 | 0.790 [0.786, 0.793] (10) | 0.199 [0.181, 0.217] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| wall_factor=5.0 | offset_0.60 | 10 | 0.846 [0.843, 0.849] (10) | 0.156 [0.137, 0.175] (10) | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | reproduced |
| wall_factor=20.0 | offset_0.00 | 10 | 0.546 [0.544, 0.548] (10) | 0.276 [0.272, 0.280] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| wall_factor=20.0 | offset_0.15 | 10 | 0.537 [0.535, 0.540] (10) | 0.344 [0.343, 0.345] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| wall_factor=20.0 | offset_0.30 | 10 | 0.527 [0.525, 0.529] (10) | 0.414 [0.413, 0.415] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| wall_factor=20.0 | offset_0.45 | 10 | 0.520 [0.518, 0.523] (10) | 0.486 [0.484, 0.487] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| wall_factor=20.0 | offset_0.60 | 10 | 0.511 [0.509, 0.513] (10) | 0.556 [0.555, 0.557] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| wall_law=surface_distance_unit_normal_v2 | offset_0.00 | 10 | 0.586 [0.583, 0.588] (10) | 0.296 [0.291, 0.301] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| wall_law=surface_distance_unit_normal_v2 | offset_0.15 | 10 | 0.574 [0.573, 0.576] (10) | 0.362 [0.362, 0.363] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| wall_law=surface_distance_unit_normal_v2 | offset_0.30 | 10 | 0.563 [0.561, 0.566] (10) | 0.432 [0.431, 0.433] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| wall_law=surface_distance_unit_normal_v2 | offset_0.45 | 10 | 0.554 [0.553, 0.556] (10) | 0.502 [0.501, 0.503] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| wall_law=surface_distance_unit_normal_v2 | offset_0.60 | 10 | 0.544 [0.541, 0.546] (10) | 0.572 [0.571, 0.573] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| wall_law=body_edge_exponential_v3 | offset_0.00 | 10 | 0.699 [0.697, 0.702] (10) | 0.350 [0.349, 0.352] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| wall_law=body_edge_exponential_v3 | offset_0.15 | 10 | 0.791 [0.789, 0.793] (10) | 0.321 [0.320, 0.322] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| wall_law=body_edge_exponential_v3 | offset_0.30 | 10 | 0.894 [0.892, 0.896] (10) | 0.297 [0.296, 0.299] (10) | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | reproduced |
| wall_law=body_edge_exponential_v3 | offset_0.45 | 10 | 1.025 [1.023, 1.027] (10) | 0.288 [0.287, 0.289] (10) | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | reproduced |
| wall_law=body_edge_exponential_v3 | offset_0.60 | 10 | 1.165 [1.163, 1.167] (10) | 0.283 [0.282, 0.283] (10) | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | reproduced |

**Arching**

| Setting | Geometry | Episodes | curved frame fraction | arch hit | unique exit passes | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| wall_factor=5.0 | door_0.8 | 30 | 0.254 [0.218, 0.290] (30) | 0/30 [0.000, 0.114] | 13.733 [12.851, 14.616] (30) | not reproduced |
| wall_factor=5.0 | door_1.2 | 30 | 0.530 [0.504, 0.556] (30) | 21/30 [0.521, 0.833] | 22.367 [21.862, 22.871] (30) | reproduced |
| wall_factor=5.0 | door_1.8 | 30 | 0.922 [0.906, 0.939] (30) | 30/30 [0.886, 1.000] | 28.133 [27.770, 28.497] (30) | reproduced |
| wall_factor=5.0 | door_2.4 | 30 | 0.996 [0.991, 1.001] (30) | 30/30 [0.886, 1.000] | 30.567 [30.262, 30.872] (30) | reproduced |
| wall_factor=20.0 | door_0.8 | 30 | 0.000 [0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 0.000 [0.000, 0.000] (30) | not reproduced |
| wall_factor=20.0 | door_1.2 | 30 | 0.012 [0.003, 0.022] (30) | 0/30 [0.000, 0.114] | 0.000 [0.000, 0.000] (30) | not reproduced |
| wall_factor=20.0 | door_1.8 | 30 | 0.944 [0.930, 0.958] (30) | 0/30 [0.000, 0.114] | 9.667 [9.351, 9.982] (30) | not reproduced |
| wall_factor=20.0 | door_2.4 | 30 | 1.000 [1.000, 1.000] (30) | 0/30 [0.000, 0.114] | 21.900 [21.600, 22.200] (30) | not reproduced |
| wall_law=surface_distance_unit_normal_v2 | door_0.8 | 30 | 0.000 [0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 0.000 [0.000, 0.000] (30) | not reproduced |
| wall_law=surface_distance_unit_normal_v2 | door_1.2 | 30 | 0.212 [0.174, 0.250] (30) | 0/30 [0.000, 0.114] | 0.033 [-0.035, 0.102] (30) | not reproduced |
| wall_law=surface_distance_unit_normal_v2 | door_1.8 | 30 | 0.983 [0.974, 0.992] (30) | 0/30 [0.000, 0.114] | 18.733 [18.475, 18.992] (30) | not reproduced |
| wall_law=surface_distance_unit_normal_v2 | door_2.4 | 30 | 1.000 [1.000, 1.000] (30) | 0/30 [0.000, 0.114] | 26.733 [26.475, 26.992] (30) | not reproduced |
| wall_law=body_edge_exponential_v3 | door_0.8 | 30 | 0.431 [0.405, 0.456] (30) | 6/30 [0.095, 0.373] | 24.400 [23.807, 24.993] (30) | not reproduced |
| wall_law=body_edge_exponential_v3 | door_1.2 | 30 | 0.632 [0.600, 0.663] (30) | 27/30 [0.744, 0.965] | 27.500 [27.178, 27.822] (30) | reproduced |
| wall_law=body_edge_exponential_v3 | door_1.8 | 30 | 0.746 [0.722, 0.770] (30) | 30/30 [0.886, 1.000] | 30.333 [29.949, 30.717] (30) | reproduced |
| wall_law=body_edge_exponential_v3 | door_2.4 | 30 | 0.899 [0.884, 0.914] (30) | 30/30 [0.886, 1.000] | 32.400 [31.966, 32.834] (30) | reproduced |

**Lanes**

| Setting | Geometry | Episodes | overlap lane index | eligible overlap s | Verdict |
| --- | --- | --- | --- | --- | --- |
| wall_factor=5.0 | 16x3.5 | 30 | 0.341 [0.281, 0.401] (30) | 14.517 [14.157, 14.876] (30) | not reproduced |
| wall_factor=5.0 | 16x5 | 30 | 0.234 [0.184, 0.284] (30) | 12.687 [12.353, 13.020] (30) | not reproduced |
| wall_factor=5.0 | 24x3.5 | 30 | 0.266 [0.211, 0.322] (30) | 17.353 [16.878, 17.828] (30) | not reproduced |
| wall_factor=5.0 | 24x5 | 30 | 0.234 [0.174, 0.295] (30) | 14.960 [14.528, 15.392] (30) | not reproduced |
| wall_factor=20.0 | 16x3.5 | 30 | 0.454 [0.404, 0.504] (30) | 17.707 [17.234, 18.179] (30) | not measurable |
| wall_factor=20.0 | 16x5 | 30 | 0.401 [0.335, 0.467] (30) | 15.170 [14.660, 15.680] (30) | not reproduced |
| wall_factor=20.0 | 24x3.5 | 30 | 0.392 [0.343, 0.440] (30) | 20.300 [19.672, 20.928] (30) | not reproduced |
| wall_factor=20.0 | 24x5 | 30 | 0.299 [0.228, 0.371] (30) | 17.500 [17.011, 17.989] (30) | not reproduced |
| wall_law=surface_distance_unit_normal_v2 | 16x3.5 | 30 | 0.416 [0.361, 0.472] (30) | 17.587 [16.920, 18.253] (30) | not reproduced |
| wall_law=surface_distance_unit_normal_v2 | 16x5 | 30 | 0.318 [0.259, 0.377] (30) | 14.870 [14.436, 15.304] (30) | not reproduced |
| wall_law=surface_distance_unit_normal_v2 | 24x3.5 | 30 | 0.439 [0.372, 0.506] (30) | 19.433 [18.712, 20.155] (30) | not measurable |
| wall_law=surface_distance_unit_normal_v2 | 24x5 | 30 | 0.317 [0.255, 0.379] (30) | 16.607 [16.225, 16.989] (30) | not reproduced |
| wall_law=body_edge_exponential_v3 | 16x3.5 | 30 | 0.300 [0.236, 0.364] (30) | 14.013 [13.497, 14.530] (30) | not reproduced |
| wall_law=body_edge_exponential_v3 | 16x5 | 30 | 0.220 [0.164, 0.277] (30) | 11.793 [11.327, 12.260] (30) | not reproduced |
| wall_law=body_edge_exponential_v3 | 24x3.5 | 30 | 0.287 [0.221, 0.353] (30) | 16.020 [15.559, 16.481] (30) | not reproduced |
| wall_law=body_edge_exponential_v3 | 24x5 | 30 | 0.196 [0.141, 0.250] (30) | 14.157 [13.725, 14.588] (30) | not reproduced |

**Vortex**

| Setting | Geometry | Episodes | persistent coherence | vortex hit | eligible crossing s | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| wall_factor=5.0 | orthogonal | 30 | 0.000 [-0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 9.717 [9.431, 10.002] (30) | not reproduced |
| wall_factor=20.0 | orthogonal | 30 | 0.000 [-0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 9.717 [9.431, 10.002] (30) | not reproduced |
| wall_law=surface_distance_unit_normal_v2 | orthogonal | 30 | 0.000 [-0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 9.717 [9.431, 10.002] (30) | not reproduced |
| wall_law=body_edge_exponential_v3 | orthogonal | 30 | 0.000 [-0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 9.717 [9.431, 10.002] (30) | not reproduced |

</details>

<details>
<summary>integration · 760 episodes</summary>

Aggregate JSON SHA-256 `5eb1cca20b50795df8cc7e89cb311bb713971e97453c1ef778694b0f221570cf`.

**Fundamental**

| Setting | Geometry | Episodes | density m2 | forward speed m s | delta lower m s | delta upper m s | delta weidmann m s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dt=0.05 | n10 | 10 | 0.160 [0.158, 0.162] (10) | 0.587 [0.586, 0.589] (10) | — (0) | — (0) | -0.753 [-0.754, -0.751] (10) | not measurable |
| dt=0.05 | n100 | 10 | 1.447 [1.440, 1.453] (10) | 0.555 [0.552, 0.558] (10) | -0.099 [-0.103, -0.096] (10) | -0.391 [-0.396, -0.386] (10) | -0.276 [-0.280, -0.273] (10) | not reproduced |
| dt=0.05 | n28 | 10 | 0.414 [0.396, 0.431] (10) | 0.600 [0.596, 0.604] (10) | — (0) | — (0) | -0.721 [-0.727, -0.715] (10) | not measurable |
| dt=0.05 | n46 | 10 | 0.672 [0.656, 0.688] (10) | 0.577 [0.572, 0.582] (10) | — (0) | — (0) | -0.652 [-0.660, -0.645] (10) | not measurable |
| dt=0.05 | n64 | 10 | 0.947 [0.941, 0.953] (10) | 0.572 [0.569, 0.575] (10) | -0.409 [-0.413, -0.405] (10) | -0.428 [-0.431, -0.425] (10) | -0.515 [-0.517, -0.513] (10) | not reproduced |
| dt=0.05 | n82 | 10 | 1.200 [1.175, 1.225] (10) | 0.563 [0.560, 0.567] (10) | -0.226 [-0.242, -0.210] (10) | -0.437 [-0.440, -0.433] (10) | -0.389 [-0.402, -0.376] (10) | not reproduced |
| dt=0.025 | n10 | 10 | 0.160 [0.158, 0.162] (10) | 0.587 [0.585, 0.589] (10) | — (0) | — (0) | -0.753 [-0.755, -0.751] (10) | not measurable |
| dt=0.025 | n100 | 10 | 1.453 [1.444, 1.462] (10) | 0.554 [0.550, 0.558] (10) | -0.097 [-0.100, -0.094] (10) | -0.387 [-0.392, -0.382] (10) | -0.274 [-0.277, -0.271] (10) | not reproduced |
| dt=0.025 | n28 | 10 | 0.414 [0.396, 0.431] (10) | 0.600 [0.596, 0.604] (10) | — (0) | — (0) | -0.721 [-0.727, -0.715] (10) | not measurable |
| dt=0.025 | n46 | 10 | 0.671 [0.654, 0.688] (10) | 0.578 [0.573, 0.582] (10) | — (0) | — (0) | -0.652 [-0.660, -0.644] (10) | not measurable |
| dt=0.025 | n64 | 10 | 0.949 [0.945, 0.953] (10) | 0.570 [0.568, 0.573] (10) | -0.409 [-0.413, -0.405] (10) | -0.430 [-0.432, -0.427] (10) | -0.515 [-0.519, -0.512] (10) | not reproduced |
| dt=0.025 | n82 | 10 | 1.200 [1.177, 1.222] (10) | 0.558 [0.554, 0.562] (10) | -0.231 [-0.247, -0.215] (10) | -0.442 [-0.446, -0.438] (10) | -0.394 [-0.408, -0.381] (10) | not reproduced |

**Head on**

| Setting | Geometry | Episodes | closest center distance m | mean lateral deflection m | fixed overlap | safe avoidance | adapted overlap | adapted safe avoidance | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dt=0.05 | offset_0.00 | 10 | 0.611 [0.610, 0.612] (10) | 0.309 [0.304, 0.314] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| dt=0.05 | offset_0.15 | 10 | 0.596 [0.596, 0.597] (10) | 0.373 [0.373, 0.374] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| dt=0.05 | offset_0.30 | 10 | 0.585 [0.584, 0.586] (10) | 0.442 [0.442, 0.443] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| dt=0.05 | offset_0.45 | 10 | 0.574 [0.572, 0.575] (10) | 0.512 [0.511, 0.512] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| dt=0.05 | offset_0.60 | 10 | 0.561 [0.559, 0.562] (10) | 0.580 [0.580, 0.581] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| dt=0.025 | offset_0.00 | 10 | 0.611 [0.611, 0.612] (10) | 0.309 [0.304, 0.315] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| dt=0.025 | offset_0.15 | 10 | 0.598 [0.597, 0.598] (10) | 0.374 [0.374, 0.374] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| dt=0.025 | offset_0.30 | 10 | 0.585 [0.585, 0.586] (10) | 0.443 [0.442, 0.443] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| dt=0.025 | offset_0.45 | 10 | 0.573 [0.573, 0.574] (10) | 0.512 [0.511, 0.512] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| dt=0.025 | offset_0.60 | 10 | 0.562 [0.561, 0.562] (10) | 0.581 [0.580, 0.581] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |

**Arching**

| Setting | Geometry | Episodes | curved frame fraction | arch hit | unique exit passes | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| dt=0.05 | door_0.8 | 30 | 0.095 [0.067, 0.123] (30) | 0/30 [0.000, 0.114] | 0.467 [0.212, 0.721] (30) | not reproduced |
| dt=0.05 | door_1.2 | 30 | 0.517 [0.480, 0.555] (30) | 17/30 [0.392, 0.726] | 12.400 [11.934, 12.866] (30) | not measurable |
| dt=0.05 | door_1.8 | 30 | 0.924 [0.905, 0.943] (30) | 28/30 [0.787, 0.982] | 23.233 [22.962, 23.505] (30) | reproduced |
| dt=0.05 | door_2.4 | 30 | 0.999 [0.999, 1.000] (30) | 30/30 [0.886, 1.000] | 28.467 [28.145, 28.788] (30) | reproduced |
| dt=0.025 | door_0.8 | 30 | 0.074 [0.052, 0.097] (30) | 0/30 [0.000, 0.114] | 0.567 [0.313, 0.820] (30) | not reproduced |
| dt=0.025 | door_1.2 | 30 | 0.510 [0.470, 0.550] (30) | 17/30 [0.392, 0.726] | 12.633 [12.301, 12.966] (30) | not measurable |
| dt=0.025 | door_1.8 | 30 | 0.932 [0.917, 0.948] (30) | 29/30 [0.833, 0.994] | 23.033 [22.716, 23.351] (30) | reproduced |
| dt=0.025 | door_2.4 | 30 | 0.998 [0.996, 1.001] (30) | 30/30 [0.886, 1.000] | 28.567 [28.217, 28.916] (30) | reproduced |

**Lanes**

| Setting | Geometry | Episodes | overlap lane index | eligible overlap s | Verdict |
| --- | --- | --- | --- | --- | --- |
| dt=0.05 | 16x3.5 | 30 | 0.427 [0.364, 0.491] (30) | 16.230 [15.775, 16.685] (30) | not reproduced |
| dt=0.05 | 16x5 | 30 | 0.231 [0.182, 0.280] (30) | 14.043 [13.583, 14.504] (30) | not reproduced |
| dt=0.05 | 24x3.5 | 30 | 0.323 [0.265, 0.381] (30) | 19.052 [18.499, 19.605] (30) | not reproduced |
| dt=0.05 | 24x5 | 30 | 0.255 [0.203, 0.308] (30) | 16.198 [15.886, 16.511] (30) | not reproduced |
| dt=0.025 | 16x3.5 | 30 | 0.416 [0.351, 0.481] (30) | 16.153 [15.662, 16.644] (30) | not reproduced |
| dt=0.025 | 16x5 | 30 | 0.244 [0.189, 0.298] (30) | 14.173 [13.748, 14.599] (30) | not reproduced |
| dt=0.025 | 24x3.5 | 30 | 0.322 [0.265, 0.378] (30) | 18.965 [18.388, 19.542] (30) | not reproduced |
| dt=0.025 | 24x5 | 30 | 0.241 [0.190, 0.291] (30) | 16.308 [15.886, 16.731] (30) | not reproduced |

**Vortex**

| Setting | Geometry | Episodes | persistent coherence | vortex hit | eligible crossing s | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| dt=0.05 | orthogonal | 30 | 0.000 [-0.000, 0.001] (30) | 0/30 [0.000, 0.114] | 9.805 [9.540, 10.070] (30) | not reproduced |
| dt=0.025 | orthogonal | 30 | 0.000 [-0.000, 0.001] (30) | 0/30 [0.000, 0.114] | 9.797 [9.495, 10.098] (30) | not reproduced |

</details>

<details>
<summary>cap · 760 episodes</summary>

Aggregate JSON SHA-256 `0b37cf10ead54c39a17db2884c62e1fa12c93119a7afa4ab53ed5b971996147f`.

**Fundamental**

| Setting | Geometry | Episodes | density m2 | forward speed m s | delta lower m s | delta upper m s | delta weidmann m s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cap_multiplier=1.3 | n10 | 10 | 0.158 [0.156, 0.160] (10) | 0.649 [0.647, 0.652] (10) | — (0) | — (0) | -0.691 [-0.693, -0.688] (10) | not measurable |
| cap_multiplier=1.3 | n100 | 10 | 1.300 [1.293, 1.307] (10) | 0.672 [0.668, 0.675] (10) | -0.058 [-0.064, -0.052] (10) | -0.328 [-0.332, -0.325] (10) | -0.230 [-0.235, -0.225] (10) | not reproduced |
| cap_multiplier=1.3 | n28 | 10 | 0.391 [0.375, 0.408] (10) | 0.669 [0.660, 0.678] (10) | — (0) | — (0) | -0.657 [-0.664, -0.649] (10) | not measurable |
| cap_multiplier=1.3 | n46 | 10 | 0.611 [0.596, 0.626] (10) | 0.669 [0.664, 0.673] (10) | — (0) | — (0) | -0.588 [-0.595, -0.580] (10) | not measurable |
| cap_multiplier=1.3 | n64 | 10 | 0.849 [0.842, 0.855] (10) | 0.674 [0.670, 0.678] (10) | — (0) | — (0) | -0.465 [-0.471, -0.460] (10) | not measurable |
| cap_multiplier=1.3 | n82 | 10 | 1.087 [1.065, 1.108] (10) | 0.671 [0.664, 0.677] (10) | -0.196 [-0.211, -0.182] (10) | -0.329 [-0.336, -0.323] (10) | -0.341 [-0.352, -0.330] (10) | not reproduced |
| cap_multiplier=1.6 | n10 | 10 | 0.157 [0.154, 0.159] (10) | 0.649 [0.646, 0.652] (10) | — (0) | — (0) | -0.691 [-0.694, -0.688] (10) | not measurable |
| cap_multiplier=1.6 | n100 | 10 | 1.221 [1.210, 1.232] (10) | 0.707 [0.701, 0.713] (10) | -0.069 [-0.077, -0.060] (10) | -0.293 [-0.299, -0.287] (10) | -0.234 [-0.242, -0.227] (10) | not reproduced |
| cap_multiplier=1.6 | n28 | 10 | 0.391 [0.378, 0.404] (10) | 0.667 [0.659, 0.676] (10) | — (0) | — (0) | -0.658 [-0.667, -0.649] (10) | not measurable |
| cap_multiplier=1.6 | n46 | 10 | 0.600 [0.587, 0.614] (10) | 0.669 [0.666, 0.673] (10) | — (0) | — (0) | -0.591 [-0.598, -0.585] (10) | not measurable |
| cap_multiplier=1.6 | n64 | 10 | 0.823 [0.814, 0.832] (10) | 0.693 [0.689, 0.698] (10) | — (0) | — (0) | -0.460 [-0.466, -0.454] (10) | not measurable |
| cap_multiplier=1.6 | n82 | 10 | 1.032 [1.015, 1.048] (10) | 0.700 [0.694, 0.706] (10) | -0.209 [-0.224, -0.194] (10) | -0.300 [-0.306, -0.294] (10) | -0.341 [-0.352, -0.330] (10) | not reproduced |

**Head on**

| Setting | Geometry | Episodes | closest center distance m | mean lateral deflection m | fixed overlap | safe avoidance | adapted overlap | adapted safe avoidance | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cap_multiplier=1.3 | offset_0.00 | 10 | 0.610 [0.608, 0.612] (10) | 0.309 [0.303, 0.314] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| cap_multiplier=1.3 | offset_0.15 | 10 | 0.595 [0.594, 0.596] (10) | 0.372 [0.372, 0.373] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| cap_multiplier=1.3 | offset_0.30 | 10 | 0.584 [0.582, 0.587] (10) | 0.442 [0.441, 0.443] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| cap_multiplier=1.3 | offset_0.45 | 10 | 0.573 [0.570, 0.575] (10) | 0.511 [0.510, 0.512] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| cap_multiplier=1.3 | offset_0.60 | 10 | 0.558 [0.557, 0.560] (10) | 0.579 [0.578, 0.580] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| cap_multiplier=1.6 | offset_0.00 | 10 | 0.610 [0.608, 0.612] (10) | 0.309 [0.303, 0.314] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| cap_multiplier=1.6 | offset_0.15 | 10 | 0.595 [0.594, 0.596] (10) | 0.372 [0.372, 0.373] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| cap_multiplier=1.6 | offset_0.30 | 10 | 0.584 [0.582, 0.587] (10) | 0.442 [0.441, 0.443] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| cap_multiplier=1.6 | offset_0.45 | 10 | 0.573 [0.570, 0.575] (10) | 0.511 [0.510, 0.512] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| cap_multiplier=1.6 | offset_0.60 | 10 | 0.558 [0.557, 0.560] (10) | 0.579 [0.578, 0.580] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |

**Arching**

| Setting | Geometry | Episodes | curved frame fraction | arch hit | unique exit passes | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| cap_multiplier=1.3 | door_0.8 | 30 | 0.046 [0.029, 0.064] (30) | 0/30 [0.000, 0.114] | 0.333 [0.129, 0.537] (30) | not reproduced |
| cap_multiplier=1.3 | door_1.2 | 30 | 0.543 [0.505, 0.582] (30) | 22/30 [0.556, 0.858] | 13.100 [12.800, 13.400] (30) | reproduced |
| cap_multiplier=1.3 | door_1.8 | 30 | 0.958 [0.947, 0.970] (30) | 23/30 [0.591, 0.882] | 24.033 [23.716, 24.351] (30) | reproduced |
| cap_multiplier=1.3 | door_2.4 | 30 | 0.997 [0.994, 1.001] (30) | 30/30 [0.886, 1.000] | 28.700 [28.344, 29.056] (30) | reproduced |
| cap_multiplier=1.6 | door_0.8 | 30 | 0.074 [0.043, 0.105] (30) | 0/30 [0.000, 0.114] | 0.333 [0.129, 0.537] (30) | not reproduced |
| cap_multiplier=1.6 | door_1.2 | 30 | 0.532 [0.500, 0.563] (30) | 21/30 [0.521, 0.833] | 12.900 [12.600, 13.200] (30) | reproduced |
| cap_multiplier=1.6 | door_1.8 | 30 | 0.950 [0.931, 0.970] (30) | 22/30 [0.556, 0.858] | 23.967 [23.607, 24.327] (30) | reproduced |
| cap_multiplier=1.6 | door_2.4 | 30 | 0.999 [0.999, 1.000] (30) | 30/30 [0.886, 1.000] | 28.633 [28.331, 28.935] (30) | reproduced |

**Lanes**

| Setting | Geometry | Episodes | overlap lane index | eligible overlap s | Verdict |
| --- | --- | --- | --- | --- | --- |
| cap_multiplier=1.3 | 16x3.5 | 30 | 0.449 [0.387, 0.510] (30) | 16.283 [15.890, 16.677] (30) | not measurable |
| cap_multiplier=1.3 | 16x5 | 30 | 0.279 [0.223, 0.335] (30) | 13.943 [13.552, 14.334] (30) | not reproduced |
| cap_multiplier=1.3 | 24x3.5 | 30 | 0.363 [0.307, 0.418] (30) | 18.847 [18.362, 19.331] (30) | not reproduced |
| cap_multiplier=1.3 | 24x5 | 30 | 0.366 [0.296, 0.435] (30) | 16.273 [15.868, 16.679] (30) | not reproduced |
| cap_multiplier=1.6 | 16x3.5 | 30 | 0.462 [0.408, 0.517] (30) | 16.107 [15.684, 16.529] (30) | not measurable |
| cap_multiplier=1.6 | 16x5 | 30 | 0.291 [0.245, 0.338] (30) | 13.987 [13.690, 14.283] (30) | not reproduced |
| cap_multiplier=1.6 | 24x3.5 | 30 | 0.357 [0.292, 0.422] (30) | 18.817 [18.300, 19.333] (30) | not reproduced |
| cap_multiplier=1.6 | 24x5 | 30 | 0.334 [0.263, 0.404] (30) | 16.093 [15.791, 16.396] (30) | not reproduced |

**Vortex**

| Setting | Geometry | Episodes | persistent coherence | vortex hit | eligible crossing s | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| cap_multiplier=1.3 | orthogonal | 30 | 0.000 [0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 10.710 [10.454, 10.966] (30) | not reproduced |
| cap_multiplier=1.6 | orthogonal | 30 | 0.000 [0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 10.823 [10.586, 11.061] (30) | not reproduced |

</details>

<details>
<summary>factorial · 3040 episodes</summary>

Aggregate JSON SHA-256 `594082131787da6da876615878945109eb19036daf9ec8d13ec24235a39a8c89`.

**Fundamental**

| Setting | Geometry | Episodes | density m2 | forward speed m s | delta lower m s | delta upper m s | delta weidmann m s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n10 | 10 | 0.143 [0.128, 0.158] (10) | 0.828 [0.776, 0.880] (10) | — (0) | — (0) | -0.512 [-0.564, -0.460] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n100 | 10 | 1.267 [1.202, 1.332] (10) | 0.737 [0.700, 0.774] (10) | -0.014 [-0.033, 0.004] (10) | -0.263 [-0.300, -0.226] (10) | -0.182 [-0.199, -0.165] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n28 | 10 | 0.366 [0.348, 0.384] (10) | 0.825 [0.788, 0.863] (10) | — (0) | — (0) | -0.504 [-0.540, -0.468] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n46 | 10 | 0.587 [0.548, 0.626] (10) | 0.771 [0.738, 0.805] (10) | — (0) | — (0) | -0.494 [-0.516, -0.472] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n64 | 10 | 0.833 [0.787, 0.879] (10) | 0.754 [0.719, 0.789] (10) | — (0) | — (0) | -0.393 [-0.423, -0.363] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n82 | 10 | 1.076 [1.048, 1.105] (10) | 0.737 [0.712, 0.763] (10) | -0.137 [-0.159, -0.115] (10) | -0.263 [-0.288, -0.237] (10) | -0.280 [-0.301, -0.259] (10) | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n10 | 10 | 0.135 [0.123, 0.148] (10) | 0.857 [0.800, 0.915] (10) | — (0) | — (0) | -0.483 [-0.540, -0.425] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n100 | 10 | 1.273 [1.210, 1.336] (10) | 0.761 [0.723, 0.800] (10) | 0.014 [-0.004, 0.032] (10) | -0.237 [-0.274, -0.201] (10) | -0.154 [-0.173, -0.136] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n28 | 10 | 0.359 [0.339, 0.379] (10) | 0.850 [0.809, 0.892] (10) | — (0) | — (0) | -0.480 [-0.520, -0.439] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n46 | 10 | 0.586 [0.549, 0.623] (10) | 0.791 [0.758, 0.824] (10) | — (0) | — (0) | -0.475 [-0.498, -0.452] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n64 | 10 | 0.846 [0.800, 0.893] (10) | 0.771 [0.731, 0.810] (10) | — (0) | — (0) | -0.370 [-0.399, -0.340] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n82 | 10 | 1.086 [1.045, 1.127] (10) | 0.755 [0.728, 0.783] (10) | -0.113 [-0.136, -0.090] (10) | -0.245 [-0.272, -0.217] (10) | -0.257 [-0.277, -0.237] (10) | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n10 | 10 | 0.142 [0.127, 0.158] (10) | 0.822 [0.772, 0.873] (10) | — (0) | — (0) | -0.517 [-0.568, -0.467] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n100 | 10 | 1.300 [1.252, 1.348] (10) | 0.662 [0.629, 0.696] (10) | -0.069 [-0.089, -0.049] (10) | -0.337 [-0.371, -0.304] (10) | -0.240 [-0.260, -0.219] (10) | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n28 | 10 | 0.368 [0.350, 0.386] (10) | 0.795 [0.759, 0.830] (10) | — (0) | — (0) | -0.534 [-0.569, -0.500] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n46 | 10 | 0.581 [0.543, 0.619] (10) | 0.745 [0.712, 0.779] (10) | — (0) | — (0) | -0.523 [-0.547, -0.498] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n64 | 10 | 0.836 [0.797, 0.874] (10) | 0.710 [0.676, 0.744] (10) | — (0) | — (0) | -0.436 [-0.460, -0.412] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n82 | 10 | 1.090 [1.057, 1.123] (10) | 0.680 [0.658, 0.702] (10) | -0.185 [-0.206, -0.164] (10) | -0.320 [-0.342, -0.298] (10) | -0.330 [-0.348, -0.312] (10) | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n10 | 10 | 0.136 [0.123, 0.149] (10) | 0.852 [0.795, 0.910] (10) | — (0) | — (0) | -0.488 [-0.545, -0.430] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n100 | 10 | 1.157 [1.110, 1.204] (10) | 0.711 [0.665, 0.756] (10) | -0.108 [-0.135, -0.081] (10) | -0.289 [-0.335, -0.244] (10) | -0.264 [-0.293, -0.234] (10) | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n28 | 10 | 0.361 [0.344, 0.379] (10) | 0.832 [0.795, 0.869] (10) | — (0) | — (0) | -0.498 [-0.534, -0.462] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n46 | 10 | 0.593 [0.561, 0.625] (10) | 0.764 [0.733, 0.795] (10) | — (0) | — (0) | -0.499 [-0.523, -0.476] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n64 | 10 | 0.808 [0.771, 0.846] (10) | 0.751 [0.705, 0.797] (10) | — (0) | — (0) | -0.409 [-0.442, -0.377] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n82 | 10 | 1.009 [0.963, 1.054] (10) | 0.733 [0.702, 0.765] (10) | -0.189 [-0.217, -0.162] (9) | -0.271 [-0.305, -0.237] (9) | -0.320 [-0.344, -0.296] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n10 | 10 | 0.091 [0.083, 0.100] (10) | 1.248 [1.175, 1.322] (10) | — (0) | — (0) | -0.092 [-0.165, -0.018] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n100 | 10 | 0.871 [0.830, 0.912] (10) | 1.139 [1.109, 1.170] (10) | 0.109 — (1) | 0.049 — (1) | 0.012 [-0.005, 0.029] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n28 | 10 | 0.232 [0.221, 0.243] (10) | 1.233 [1.200, 1.266] (10) | — (0) | — (0) | -0.107 [-0.139, -0.074] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n46 | 10 | 0.384 [0.363, 0.404] (10) | 1.168 [1.140, 1.196] (10) | — (0) | — (0) | -0.158 [-0.185, -0.132] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n64 | 10 | 0.567 [0.538, 0.596] (10) | 1.156 [1.123, 1.188] (10) | — (0) | — (0) | -0.118 [-0.143, -0.094] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | n82 | 10 | 0.732 [0.702, 0.762] (10) | 1.141 [1.119, 1.164] (10) | — (0) | — (0) | -0.058 [-0.074, -0.042] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n10 | 10 | 0.085 [0.077, 0.093] (10) | 1.291 [1.203, 1.379] (10) | — (0) | — (0) | -0.049 [-0.137, 0.039] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n100 | 10 | 0.850 [0.806, 0.894] (10) | 1.159 [1.126, 1.191] (10) | 0.117 — (1) | 0.068 — (1) | 0.020 [0.005, 0.034] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n28 | 10 | 0.220 [0.206, 0.233] (10) | 1.264 [1.232, 1.297] (10) | — (0) | — (0) | -0.075 [-0.107, -0.043] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n46 | 10 | 0.370 [0.346, 0.395] (10) | 1.199 [1.164, 1.235] (10) | — (0) | — (0) | -0.129 [-0.162, -0.097] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n64 | 10 | 0.548 [0.517, 0.579] (10) | 1.177 [1.140, 1.214] (10) | — (0) | — (0) | -0.104 [-0.132, -0.076] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | n82 | 10 | 0.712 [0.678, 0.747] (10) | 1.163 [1.138, 1.188] (10) | — (0) | — (0) | -0.046 [-0.063, -0.030] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n10 | 10 | 0.092 [0.084, 0.101] (10) | 1.238 [1.167, 1.310] (10) | — (0) | — (0) | -0.102 [-0.173, -0.030] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n100 | 10 | 0.937 [0.891, 0.984] (10) | 1.058 [1.024, 1.093] (10) | 0.082 [0.053, 0.111] (5) | 0.028 [-0.019, 0.074] (5) | -0.034 [-0.048, -0.019] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n28 | 10 | 0.239 [0.226, 0.251] (10) | 1.198 [1.165, 1.230] (10) | — (0) | — (0) | -0.142 [-0.174, -0.109] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n46 | 10 | 0.394 [0.371, 0.417] (10) | 1.135 [1.102, 1.168] (10) | — (0) | — (0) | -0.189 [-0.220, -0.159] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n64 | 10 | 0.588 [0.555, 0.621] (10) | 1.111 [1.080, 1.143] (10) | — (0) | — (0) | -0.154 [-0.175, -0.133] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | n82 | 10 | 0.771 [0.743, 0.799] (10) | 1.074 [1.055, 1.093] (10) | — (0) | — (0) | -0.106 [-0.121, -0.092] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n10 | 10 | 0.086 [0.078, 0.094] (10) | 1.288 [1.200, 1.376] (10) | — (0) | — (0) | -0.052 [-0.140, 0.036] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n100 | 10 | 0.825 [0.783, 0.867] (10) | 1.120 [1.083, 1.156] (10) | — (0) | — (0) | -0.032 [-0.051, -0.014] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n28 | 10 | 0.225 [0.211, 0.238] (10) | 1.240 [1.208, 1.271] (10) | — (0) | — (0) | -0.100 [-0.131, -0.069] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n46 | 10 | 0.374 [0.354, 0.395] (10) | 1.181 [1.147, 1.215] (10) | — (0) | — (0) | -0.147 [-0.179, -0.115] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n64 | 10 | 0.550 [0.519, 0.582] (10) | 1.162 [1.124, 1.199] (10) | — (0) | — (0) | -0.118 [-0.145, -0.091] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | n82 | 10 | 0.702 [0.663, 0.741] (10) | 1.141 [1.105, 1.178] (10) | — (0) | — (0) | -0.073 [-0.096, -0.049] (10) | not measurable |

**Head on**

| Setting | Geometry | Episodes | closest center distance m | mean lateral deflection m | fixed overlap | safe avoidance | adapted overlap | adapted safe avoidance | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.00 | 10 | 0.502 [0.484, 0.520] (10) | 0.264 [0.247, 0.282] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.15 | 10 | 0.500 [0.487, 0.514] (10) | 0.285 [0.240, 0.330] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.30 | 10 | 0.479 [0.457, 0.500] (10) | 0.362 [0.307, 0.417] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.45 | 10 | 0.469 [0.434, 0.504] (10) | 0.419 [0.344, 0.495] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.60 | 10 | 0.460 [0.409, 0.510] (10) | 0.476 [0.378, 0.574] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.00 | 10 | 0.574 [0.553, 0.595] (10) | 0.287 [0.277, 0.297] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.15 | 10 | 0.661 [0.639, 0.684] (10) | 0.256 [0.244, 0.267] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.30 | 10 | 0.757 [0.733, 0.781] (10) | 0.229 [0.217, 0.241] (10) | 9/10 [0.596, 0.982] | 1/10 [0.018, 0.404] | 9/10 [0.596, 0.982] | 1/10 [0.018, 0.404] | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.45 | 10 | 0.864 [0.838, 0.891] (10) | 0.207 [0.194, 0.220] (10) | 1/10 [0.018, 0.404] | 9/10 [0.596, 0.982] | 1/10 [0.018, 0.404] | 9/10 [0.596, 0.982] | reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.60 | 10 | 0.988 [0.953, 1.022] (10) | 0.194 [0.176, 0.211] (10) | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.00 | 10 | 0.660 [0.637, 0.683] (10) | 0.340 [0.323, 0.358] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.15 | 10 | 0.657 [0.642, 0.673] (10) | 0.363 [0.313, 0.413] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.30 | 10 | 0.659 [0.634, 0.684] (10) | 0.401 [0.317, 0.485] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.45 | 10 | 0.627 [0.596, 0.658] (10) | 0.499 [0.419, 0.579] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.60 | 10 | 0.618 [0.575, 0.660] (10) | 0.557 [0.456, 0.658] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.00 | 10 | 0.769 [0.741, 0.797] (10) | 0.384 [0.370, 0.398] (10) | 9/10 [0.596, 0.982] | 1/10 [0.018, 0.404] | 9/10 [0.596, 0.982] | 1/10 [0.018, 0.404] | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.15 | 10 | 0.846 [0.816, 0.875] (10) | 0.348 [0.333, 0.362] (10) | 1/10 [0.018, 0.404] | 9/10 [0.596, 0.982] | 1/10 [0.018, 0.404] | 9/10 [0.596, 0.982] | reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.30 | 10 | 0.931 [0.900, 0.962] (10) | 0.315 [0.300, 0.331] (10) | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.45 | 10 | 1.022 [0.991, 1.053] (10) | 0.286 [0.270, 0.302] (10) | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.60 | 10 | 1.120 [1.087, 1.154] (10) | 0.260 [0.244, 0.277] (10) | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.00 | 10 | 0.449 [0.440, 0.457] (10) | 0.240 [0.223, 0.257] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.15 | 10 | 0.490 [0.483, 0.498] (10) | 0.208 [0.185, 0.232] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.30 | 10 | 0.538 [0.532, 0.544] (10) | 0.182 [0.155, 0.210] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.45 | 10 | 0.592 [0.587, 0.597] (10) | 0.155 [0.129, 0.182] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.60 | 10 | 0.622 [0.562, 0.683] (10) | 0.159 [0.071, 0.247] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.00 | 10 | 0.508 [0.496, 0.519] (10) | 0.254 [0.248, 0.259] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.15 | 10 | 0.591 [0.579, 0.603] (10) | 0.221 [0.214, 0.227] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.30 | 10 | 0.683 [0.670, 0.696] (10) | 0.191 [0.185, 0.198] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.45 | 10 | 0.784 [0.770, 0.798] (10) | 0.167 [0.160, 0.174] (10) | 9/10 [0.596, 0.982] | 1/10 [0.018, 0.404] | 9/10 [0.596, 0.982] | 1/10 [0.018, 0.404] | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.60 | 10 | 0.895 [0.880, 0.910] (10) | 0.147 [0.140, 0.155] (10) | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.00 | 10 | 0.586 [0.574, 0.599] (10) | 0.307 [0.291, 0.324] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.15 | 10 | 0.626 [0.615, 0.637] (10) | 0.273 [0.250, 0.295] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.30 | 10 | 0.668 [0.658, 0.678] (10) | 0.245 [0.218, 0.273] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.45 | 10 | 0.713 [0.706, 0.720] (10) | 0.220 [0.191, 0.250] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | offset_0.60 | 10 | 0.762 [0.756, 0.768] (10) | 0.192 [0.163, 0.222] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.00 | 10 | 0.676 [0.660, 0.693] (10) | 0.338 [0.330, 0.346] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.15 | 10 | 0.751 [0.734, 0.767] (10) | 0.300 [0.292, 0.309] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.30 | 10 | 0.833 [0.816, 0.851] (10) | 0.267 [0.258, 0.275] (10) | 1/10 [0.018, 0.404] | 9/10 [0.596, 0.982] | 1/10 [0.018, 0.404] | 9/10 [0.596, 0.982] | reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.45 | 10 | 0.921 [0.903, 0.938] (10) | 0.235 [0.227, 0.244] (10) | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | offset_0.60 | 10 | 1.017 [0.998, 1.036] (10) | 0.209 [0.199, 0.218] (10) | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | reproduced |

**Arching**

| Setting | Geometry | Episodes | curved frame fraction | arch hit | unique exit passes | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | door_0.8 | 30 | 0.393 [0.344, 0.442] (30) | 5/30 [0.073, 0.336] | 7.500 [7.075, 7.925] (30) | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | door_1.2 | 30 | 0.774 [0.730, 0.818] (30) | 29/30 [0.833, 0.994] | 17.533 [17.026, 18.040] (30) | reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | door_1.8 | 30 | 0.996 [0.992, 1.000] (30) | 30/30 [0.886, 1.000] | 22.833 [22.269, 23.397] (30) | reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | door_2.4 | 30 | 1.000 [1.000, 1.000] (30) | 30/30 [0.886, 1.000] | 24.267 [23.730, 24.803] (30) | reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | door_0.8 | 30 | 0.502 [0.463, 0.541] (30) | 17/30 [0.392, 0.726] | 18.767 [18.149, 19.384] (30) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | door_1.2 | 30 | 0.763 [0.734, 0.792] (30) | 30/30 [0.886, 1.000] | 21.667 [21.084, 22.250] (30) | reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | door_1.8 | 30 | 0.850 [0.829, 0.871] (30) | 30/30 [0.886, 1.000] | 24.067 [23.495, 24.638] (30) | reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | door_2.4 | 30 | 0.935 [0.922, 0.948] (30) | 30/30 [0.886, 1.000] | 27.300 [26.780, 27.820] (30) | reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | door_0.8 | 30 | 0.229 [0.183, 0.274] (30) | 1/30 [0.006, 0.167] | 8.900 [8.426, 9.374] (30) | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | door_1.2 | 30 | 0.490 [0.448, 0.532] (30) | 13/30 [0.274, 0.608] | 17.733 [17.206, 18.261] (30) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | door_1.8 | 30 | 0.903 [0.880, 0.926] (30) | 30/30 [0.886, 1.000] | 21.867 [21.478, 22.256] (30) | reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | door_2.4 | 30 | 0.993 [0.988, 0.998] (30) | 30/30 [0.886, 1.000] | 23.367 [22.934, 23.800] (30) | reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | door_0.8 | 30 | 0.335 [0.303, 0.367] (30) | 0/30 [0.000, 0.114] | 14.533 [13.915, 15.151] (30) | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | door_1.2 | 30 | 0.481 [0.449, 0.514] (30) | 12/30 [0.246, 0.577] | 17.500 [16.930, 18.070] (30) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | door_1.8 | 30 | 0.625 [0.595, 0.656] (30) | 28/30 [0.787, 0.982] | 19.967 [19.425, 20.508] (30) | reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | door_2.4 | 30 | 0.722 [0.690, 0.755] (30) | 30/30 [0.886, 1.000] | 22.000 [21.472, 22.528] (30) | reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | door_0.8 | 30 | 0.646 [0.584, 0.707] (30) | 24/30 [0.627, 0.905] | 13.967 [13.545, 14.388] (30) | reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | door_1.2 | 30 | 0.991 [0.986, 0.996] (30) | 30/30 [0.886, 1.000] | 22.267 [21.875, 22.658] (30) | reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | door_1.8 | 30 | 1.000 [1.000, 1.000] (30) | 30/30 [0.886, 1.000] | 25.800 [25.379, 26.221] (30) | reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | door_2.4 | 30 | 0.998 [0.996, 1.000] (30) | 30/30 [0.886, 1.000] | 27.367 [26.923, 27.810] (30) | reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | door_0.8 | 30 | 0.578 [0.547, 0.608] (30) | 25/30 [0.664, 0.927] | 17.833 [16.989, 18.677] (30) | reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | door_1.2 | 30 | 0.836 [0.811, 0.860] (30) | 30/30 [0.886, 1.000] | 20.033 [19.187, 20.880] (30) | reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | door_1.8 | 30 | 0.918 [0.904, 0.931] (30) | 30/30 [0.886, 1.000] | 24.967 [24.230, 25.704] (30) | reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | door_2.4 | 30 | 0.967 [0.957, 0.978] (30) | 30/30 [0.886, 1.000] | 30.700 [30.056, 31.344] (30) | reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | door_0.8 | 30 | 0.408 [0.350, 0.466] (30) | 8/30 [0.142, 0.444] | 11.400 [10.832, 11.968] (30) | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | door_1.2 | 30 | 0.727 [0.680, 0.775] (30) | 29/30 [0.833, 0.994] | 18.667 [18.173, 19.160] (30) | reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | door_1.8 | 30 | 0.957 [0.939, 0.975] (30) | 30/30 [0.886, 1.000] | 22.767 [22.300, 23.234] (30) | reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | door_2.4 | 30 | 0.997 [0.995, 0.999] (30) | 30/30 [0.886, 1.000] | 24.967 [24.581, 25.353] (30) | reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | door_0.8 | 30 | 0.378 [0.347, 0.409] (30) | 3/30 [0.035, 0.256] | 12.800 [12.259, 13.341] (30) | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | door_1.2 | 30 | 0.595 [0.556, 0.634] (30) | 22/30 [0.556, 0.858] | 16.100 [15.397, 16.803] (30) | reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | door_1.8 | 30 | 0.736 [0.706, 0.765] (30) | 30/30 [0.886, 1.000] | 19.500 [18.906, 20.094] (30) | reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | door_2.4 | 30 | 0.820 [0.797, 0.843] (30) | 30/30 [0.886, 1.000] | 22.767 [22.104, 23.429] (30) | reproduced |

**Lanes**

| Setting | Geometry | Episodes | overlap lane index | eligible overlap s | Verdict |
| --- | --- | --- | --- | --- | --- |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | 16x3.5 | 30 | 0.428 [0.369, 0.486] (30) | 13.687 [12.838, 14.535] (30) | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | 16x5 | 30 | 0.271 [0.219, 0.323] (30) | 12.803 [11.882, 13.725] (30) | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | 24x3.5 | 30 | 0.323 [0.274, 0.372] (30) | 15.463 [14.464, 16.462] (30) | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | 24x5 | 30 | 0.286 [0.243, 0.328] (30) | 14.597 [13.608, 15.585] (30) | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | 16x3.5 | 30 | 0.278 [0.216, 0.340] (30) | 12.650 [11.738, 13.562] (30) | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | 16x5 | 30 | 0.185 [0.149, 0.221] (30) | 11.450 [10.718, 12.182] (30) | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | 24x3.5 | 30 | 0.236 [0.188, 0.284] (30) | 13.937 [13.126, 14.748] (30) | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | 24x5 | 30 | 0.180 [0.150, 0.210] (30) | 13.327 [12.462, 14.192] (30) | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | 16x3.5 | 30 | 0.501 [0.436, 0.565] (30) | 15.090 [14.072, 16.108] (30) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | 16x5 | 30 | 0.341 [0.278, 0.404] (30) | 14.060 [13.023, 15.097] (30) | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | 24x3.5 | 30 | 0.458 [0.403, 0.512] (30) | 16.343 [15.249, 17.437] (30) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | 24x5 | 30 | 0.391 [0.321, 0.462] (30) | 15.693 [14.484, 16.903] (30) | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | 16x3.5 | 30 | 0.432 [0.353, 0.511] (30) | 13.800 [12.775, 14.825] (30) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | 16x5 | 30 | 0.320 [0.260, 0.381] (30) | 13.800 [12.741, 14.859] (30) | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | 24x3.5 | 30 | 0.382 [0.314, 0.450] (30) | 16.103 [14.866, 17.340] (30) | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | 24x5 | 30 | 0.289 [0.232, 0.345] (30) | 14.707 [13.779, 15.634] (30) | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | 16x3.5 | 30 | 0.333 [0.278, 0.388] (30) | 7.420 [7.006, 7.834] (30) | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | 16x5 | 30 | 0.210 [0.161, 0.259] (30) | 6.990 [6.538, 7.442] (30) | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | 24x3.5 | 30 | 0.353 [0.291, 0.416] (30) | 8.660 [8.147, 9.173] (30) | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | 24x5 | 30 | 0.261 [0.209, 0.313] (30) | 7.843 [7.387, 8.299] (30) | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | 16x3.5 | 30 | 0.199 [0.155, 0.243] (30) | 7.050 [6.656, 7.444] (30) | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | 16x5 | 30 | 0.160 [0.114, 0.205] (30) | 5.980 [5.610, 6.350] (30) | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | 24x3.5 | 30 | 0.192 [0.154, 0.229] (30) | 8.347 [7.891, 8.802] (30) | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | 24x5 | 30 | 0.171 [0.132, 0.209] (30) | 7.630 [7.152, 8.108] (30) | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | 16x3.5 | 30 | 0.469 [0.393, 0.545] (30) | 8.837 [8.346, 9.327] (30) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | 16x5 | 30 | 0.268 [0.196, 0.340] (30) | 7.970 [7.495, 8.445] (30) | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | 24x3.5 | 30 | 0.450 [0.384, 0.517] (30) | 9.463 [8.977, 9.950] (30) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | 24x5 | 30 | 0.303 [0.240, 0.366] (30) | 9.037 [8.439, 9.635] (30) | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | 16x3.5 | 30 | 0.335 [0.273, 0.397] (30) | 7.603 [7.086, 8.120] (30) | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | 16x5 | 30 | 0.218 [0.161, 0.276] (30) | 7.277 [6.870, 7.684] (30) | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | 24x3.5 | 30 | 0.345 [0.290, 0.401] (30) | 9.100 [8.555, 9.645] (30) | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | 24x5 | 30 | 0.224 [0.174, 0.274] (30) | 8.603 [8.181, 9.026] (30) | not reproduced |

**Vortex**

| Setting | Geometry | Episodes | persistent coherence | vortex hit | eligible crossing s | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | orthogonal | 30 | 0.001 [-0.000, 0.001] (30) | 0/30 [0.000, 0.114] | 9.010 [8.435, 9.585] (30) | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | orthogonal | 30 | 0.001 [-0.000, 0.001] (30) | 0/30 [0.000, 0.114] | 9.010 [8.435, 9.585] (30) | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | orthogonal | 30 | 0.000 [-0.000, 0.001] (30) | 0/30 [0.000, 0.114] | 9.313 [8.564, 10.063] (30) | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | orthogonal | 30 | 0.000 [-0.000, 0.001] (30) | 0/30 [0.000, 0.114] | 9.313 [8.564, 10.063] (30) | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | orthogonal | 30 | 0.000 [0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 5.670 [5.366, 5.974] (30) | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | orthogonal | 30 | 0.000 [0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 5.670 [5.366, 5.974] (30) | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | orthogonal | 30 | 0.000 [0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 6.180 [5.866, 6.494] (30) | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | orthogonal | 30 | 0.000 [0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 6.180 [5.866, 6.494] (30) | not reproduced |

</details>

<details>
<summary>density-check · 270 episodes</summary>

Aggregate JSON SHA-256 `4e82aac9e08e2d5e6e6a9eb0572c324dd1c7aa1b3b8c2cb39e652fc1ac62c94f`.

**Fundamental**

| Setting | Geometry | Episodes | density m2 | forward speed m s | delta lower m s | delta upper m s | delta weidmann m s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| development default | reservoir_n120 | 10 | 0.940 [0.936, 0.945] (10) | 0.580 [0.575, 0.585] (10) | -0.407 [-0.412, -0.401] (10) | -0.420 [-0.425, -0.415] (10) | -0.510 [-0.514, -0.505] (10) | not reproduced |
| development default | reservoir_n154 | 10 | 1.209 [1.196, 1.221] (10) | 0.574 [0.571, 0.578] (10) | -0.209 [-0.218, -0.201] (10) | -0.426 [-0.429, -0.422] (10) | -0.374 [-0.381, -0.366] (10) | not reproduced |
| development default | reservoir_n184 | 10 | 1.435 [1.423, 1.448] (10) | 0.575 [0.572, 0.578] (10) | -0.084 [-0.090, -0.078] (10) | -0.380 [-0.389, -0.370] (10) | -0.261 [-0.267, -0.255] (10) | not reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n120 | 10 | 0.934 [0.896, 0.973] (10) | 0.818 [0.789, 0.846] (10) | -0.158 [-0.203, -0.112] (5) | -0.200 [-0.261, -0.139] (5) | -0.276 [-0.295, -0.257] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n154 | 10 | 1.208 [1.152, 1.264] (10) | 0.787 [0.758, 0.816] (10) | 0.000 [-0.027, 0.028] (10) | -0.213 [-0.242, -0.184] (10) | -0.162 [-0.187, -0.138] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n184 | 10 | 1.422 [1.371, 1.472] (10) | 0.792 [0.773, 0.810] (10) | 0.124 [0.088, 0.161] (10) | -0.169 [-0.215, -0.123] (10) | -0.052 [-0.088, -0.015] (10) | reproduced |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n120 | 10 | 0.930 [0.890, 0.969] (10) | 0.831 [0.806, 0.855] (10) | -0.144 [-0.200, -0.088] (5) | -0.184 [-0.239, -0.128] (5) | -0.265 [-0.287, -0.244] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n154 | 10 | 1.208 [1.158, 1.258] (10) | 0.804 [0.775, 0.832] (10) | 0.018 [-0.010, 0.045] (10) | -0.196 [-0.225, -0.168] (10) | -0.145 [-0.171, -0.119] (10) | not measurable |
| mean=0.9, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n184 | 10 | 1.395 [1.353, 1.438] (10) | 0.810 [0.790, 0.829] (10) | 0.130 [0.095, 0.165] (10) | -0.165 [-0.200, -0.129] (10) | -0.046 [-0.080, -0.011] (10) | reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n120 | 10 | 0.936 [0.893, 0.979] (10) | 0.790 [0.759, 0.821] (10) | -0.182 [-0.231, -0.133] (6) | -0.225 [-0.275, -0.175] (6) | -0.302 [-0.327, -0.277] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n154 | 10 | 1.203 [1.148, 1.258] (10) | 0.741 [0.715, 0.767] (10) | -0.048 [-0.075, -0.021] (10) | -0.259 [-0.285, -0.233] (10) | -0.210 [-0.234, -0.186] (10) | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n184 | 10 | 1.410 [1.364, 1.457] (10) | 0.727 [0.709, 0.746] (10) | 0.055 [0.018, 0.091] (10) | -0.238 [-0.277, -0.198] (10) | -0.121 [-0.157, -0.086] (10) | reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n120 | 10 | 0.888 [0.860, 0.916] (10) | 0.818 [0.784, 0.852] (10) | -0.231 — (1) | -0.244 — (1) | -0.300 [-0.325, -0.276] (10) | not measurable |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n154 | 10 | 1.075 [1.051, 1.098] (10) | 0.775 [0.741, 0.810] (10) | -0.100 [-0.121, -0.080] (10) | -0.225 [-0.259, -0.190] (10) | -0.243 [-0.267, -0.219] (10) | not reproduced |
| mean=0.9, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n184 | 10 | 1.193 [1.159, 1.228] (10) | 0.761 [0.743, 0.779] (10) | -0.033 [-0.068, 0.002] (10) | -0.239 [-0.257, -0.221] (10) | -0.195 [-0.226, -0.164] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n120 | 10 | 0.884 [0.852, 0.916] (10) | 1.249 [1.226, 1.273] (10) | 0.233 [0.115, 0.351] (2) | 0.221 [0.186, 0.256] (2) | 0.129 [0.107, 0.151] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n154 | 10 | 1.175 [1.129, 1.221] (10) | 1.227 [1.205, 1.250] (10) | 0.421 [0.399, 0.443] (10) | 0.227 [0.205, 0.250] (10) | 0.262 [0.243, 0.281] (10) | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n184 | 10 | 1.404 [1.374, 1.434] (10) | 1.229 [1.198, 1.260] (10) | 0.554 [0.521, 0.587] (10) | 0.251 [0.214, 0.288] (10) | 0.378 [0.345, 0.411] (10) | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n120 | 10 | 0.894 [0.859, 0.929] (10) | 1.262 [1.239, 1.286] (10) | 0.268 [0.246, 0.289] (3) | 0.244 [0.213, 0.276] (3) | 0.147 [0.124, 0.171] (10) | not measurable |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n154 | 10 | 1.162 [1.119, 1.206] (10) | 1.249 [1.228, 1.269] (10) | 0.434 [0.413, 0.455] (10) | 0.249 [0.228, 0.269] (10) | 0.277 [0.259, 0.294] (10) | not reproduced |
| mean=1.34, social_factor=5.1, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n184 | 10 | 1.399 [1.365, 1.432] (10) | 1.248 [1.219, 1.278] (10) | 0.570 [0.540, 0.601] (10) | 0.272 [0.238, 0.305] (10) | 0.395 [0.364, 0.425] (10) | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n120 | 10 | 0.889 [0.860, 0.919] (10) | 1.214 [1.186, 1.241] (10) | 0.200 [0.182, 0.218] (3) | 0.187 [0.180, 0.194] (3) | 0.096 [0.073, 0.119] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n154 | 10 | 1.172 [1.123, 1.221] (10) | 1.174 [1.147, 1.201] (10) | 0.366 [0.343, 0.388] (10) | 0.174 [0.147, 0.201] (10) | 0.207 [0.188, 0.227] (10) | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=legacy_shifted_gradient_v1 | reservoir_n184 | 10 | 1.395 [1.366, 1.425] (10) | 1.158 [1.131, 1.185] (10) | 0.478 [0.448, 0.508] (10) | 0.179 [0.147, 0.210] (10) | 0.302 [0.273, 0.332] (10) | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n120 | 10 | 0.852 [0.825, 0.880] (10) | 1.261 [1.238, 1.284] (10) | — (0) | — (0) | 0.123 [0.102, 0.145] (10) | not measurable |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n154 | 10 | 1.055 [1.012, 1.099] (10) | 1.238 [1.205, 1.271] (10) | 0.346 [0.321, 0.371] (10) | 0.238 [0.205, 0.271] (10) | 0.209 [0.186, 0.232] (10) | not reproduced |
| mean=1.34, social_factor=10.2, std=0.26, wall_law=body_edge_exponential_v3 | reservoir_n184 | 10 | 1.195 [1.166, 1.223] (10) | 1.213 [1.184, 1.242] (10) | 0.420 [0.386, 0.455] (10) | 0.213 [0.184, 0.242] (10) | 0.258 [0.225, 0.291] (10) | not reproduced |

</details>
