# CROWDFIX crowd-remedy ablation

<!-- AI-GENERATED - NEEDS-REVIEW -->

## Premise and comparator

The supplied baseline numbers match the published #10591 held-out table. It reports 76/240 passes and 7/12 locks for the released law versus 207/240 and 5/12 for grouped wall contact at 1.2 m. At 2.2 m it reports 52/240 and 4/12 versus 240/240 and 0/12. Its separate 1.2 m unidirectional medians are 0.000 and 0.662 persons/(m·s). The earlier #10590 comparison found 0/30 lone passes at 1.2 m across its five wall variants. The training fixtures in #10591 use 1.4 and 1.8 m counterflow and 1.1 m unidirectional flow. [Wall-law comparison](wall_force_comparison.md) · [Grouped wall evidence](grouped_wall_calibration.md)

The released pedestrian interaction already uses relative velocity in its interaction direction and exponential range. O2 replaces it with a force based on explicit projected collision time. Free speeds, speed cap, body radius, goal relaxation, groups and the wall profile stay fixed across active arms. The wall profile uses the isotropic capped exponential with amplitude 3.5 m/s², range 0.025 m and cutoff 0.20 m, plus frictionless swept-disc contact. #10575 separately evaluates independent speed caps and adaptive desired speeds. [Speed work package](https://github.com/ll7/robot_sf_ll7/issues/10575)

## Treatments and test design

| Option | Development implementation |
|---|---|
| O1 | Independent isotropic acceleration per walker and step, sampled uniformly in a disc, with maximum magnitude 0.05, 0.15 or 0.30 m/s². A dedicated stream keyed by trial seed and step makes force diagnostics repeatable. Helbing and Molnár motivate the fluctuation term. Distribution, amplitudes and discretization are experiment choices. [Helbing and Molnár 1995, §§III–IV](https://arxiv.org/pdf/cond-mat/9805244#page=6) |
| O2 | Replace the released pair force with the spatial gradient of the Karamouzas et al. TTC potential, using coefficient 1.5 and decay time 3 s. Use a 0.1 s floor for force magnitude, a 4 m/s² cap per pair, and a 6 s lookahead. Existing overlaps and misses contribute zero to this term. The floor, cap and maximum lookahead are experiment choices. Zanlungo et al. use a separate earliest-encounter rule to choose when to extrapolate all neighbours. [Karamouzas, Skinner and Guy 2014, eq. 3 and supplement eq. S2](https://arxiv.org/pdf/1412.1082#page=10) · [Zanlungo, Ikeda and Kanda 2011, eq. 10](https://zanlungo.github.io/docs/papers/2011_epl.pdf#page=5) |
| O3 | Add the compression and sliding-friction terms of Helbing, Farkas and Vicsek. Equal-mass acceleration coefficients are 50 s⁻² and 8 m⁻¹s⁻¹, selected as a mild penalty for the existing integration step. Finite overlap remains possible. #10101 item 1 also has a separately developed projection candidate in #10104. This run measures the compliant alternative on the same grouped walls and leaves the contact decision open. [Helbing, Farkas and Vicsek 2000, eq. 2](https://arxiv.org/pdf/cond-mat/0009448#page=4) · [Contact scope](https://github.com/ll7/robot_sf_ll7/issues/10101) · [Projection draft](https://github.com/ll7/robot_sf_ll7/pull/10104) |
| O4 | A two-direction reservation at a straight opening at most 5 cm wider than two disc diameters. An existing occupant has priority. Otherwise the nearer approach reserves the opening. The other direction brakes at a line 0.8 m beyond the aperture’s body-clearance boundary. After 3 s of opposing demand, the reservation stops admitting followers, lets occupants exit, then hands over. A committed opposing walker always takes priority. This is a tactical layer outside the pure social-force model. Its imposed direction switches have a different mechanism from emergent bursts. [Helbing and Molnár 1995, §IV](https://arxiv.org/pdf/cond-mat/9805244#page=8) |

Use paired native trials on the exact #10591 fixture definitions. Training has ten development placements per case and held-out has twelve different placements on the separate geometries. The released and grouped-wall controls are rerun on those placements, so their values can differ from the historical premise. Keep exploratory combinations confined to the same frozen held-out roster. Training suggested O2+O3 because O2 improved wide counterflow and median discharge while O3 reduced overlap. Add O4 to that pair to measure its incremental effect. Add the lowest-noise O1 dose to O3 to check whether a small perturbation helps a contact-rich crowd while limiting steady jitter. A full factorial and an empirical fit were outside this diagnostic's scope.

Counterflow cells give **whole-disc passes / locked trials / fully completed trials**. Each width has 200 walker opportunities and ten trials in training, 240 and twelve in holdout. A lock is incomplete passage with no qualifying crossing in the final 10 s of the 60 s trial. The flow estimate is median specific discharge across trials, using qualifying centre crossings and the time between first and last. The 1.1 m training fixture uses the 1.2 m reference as a proxy. The 1.2 m reference is 1.77 persons/(m·s), calculated from the 0.47 s mean headway in Kretz et al. Table 3. The engineering band is 1.42–2.12. [Kretz, Grünebohm and Schreckenberg 2006, Table 3](https://arxiv.org/pdf/physics/0610077#page=19)

Penetration counts pedestrian-trials with a swept body clearance below −1 mm and gives worst depth. Wall/cruise gives median final head-on clearance and plain-corridor median cruise clearance in cm. Lone counts include the nine held-out passage or route-completion geometries and exclude deliberate stops and clearance probes. Switch counts are medians across trials, based on runs of equal direction in the timestamp-ordered qualifying crossings, with exact ties ordered by walker index. Speed is the median of trial means in m/s including stalled walkers. Jitter is the largest trial P95 of half the absolute second difference of speed and lateral velocity, in mm/s per sample. Crowd jitter includes legitimate steering and braking. The plain clearance corridor isolates steadier motion. Uni. overlap counts body overlaps beyond 1 mm as a percentage of pedestrian pair-samples, with the median shown across trials.

## Pareto results

The frontier maximizes passage at both widths and lone passage, and minimizes locks at both widths, flow distance to the reference band and wall penetrations. The second table shows dynamics and overlap separately. The training frontier is released, grouped-wall, O1-0.15, O1-0.30, O2, O3, O1-0.05+O3 and O2+O3+O4. The held-out frontier is grouped-wall, O1-0.15, O2, O4, O1-0.05+O3 and O2+O3. A nondominated profile may still miss an absolute target.

### Training

| Profile | CF 1.4 m | CF 1.8 m | Flow 1.1 m | Uni. passed | Lone passed | Pen./depth cm | Wall/cruise cm |
|---|---|---|---|---|---|---|---|
| released | 150/0/0 | 200/0/10 | 0.000 | 0/240 | 0/10 | 228/35.00 | 80.73/71.61 |
| grouped-wall | 180/10/0 | 191/4/5 | 0.975 | 208/240 | 10/10 | 0/0.00 | 2.47/13.08 |
| O1-0.05 | 180/10/0 | 188/5/3 | 0.824 | 210/240 | 10/10 | 0/0.00 | 2.49/12.97 |
| O1-0.15 | 180/10/0 | 196/1/6 | 0.389 | 217/240 | 10/10 | 0/0.00 | 2.52/12.99 |
| O1-0.30 | 180/10/0 | 196/2/7 | 0.504 | 218/240 | 10/10 | 0/0.00 | 2.56/13.83 |
| O2 | 154/10/0 | 200/0/10 | 1.125 | 168/240 | 10/10 | 0/0.00 | 2.47/13.08 |
| O3 | 178/9/0 | 188/6/4 | 1.058 | 200/240 | 10/10 | 0/0.00 | 2.47/13.08 |
| O4 | 160/10/0 | 191/4/5 | 0.975 | 208/240 | 10/10 | 0/0.00 | 2.47/13.08 |
| O1-0.05+O3 | 180/10/0 | 185/6/0 | 1.026 | 200/240 | 10/10 | 0/0.00 | 2.49/12.97 |
| O2+O3 | 142/4/0 | 195/2/7 | 0.489 | 207/240 | 10/10 | 0/0.00 | 2.47/13.08 |
| O2+O3+O4 | 157/1/0 | 195/2/7 | 0.489 | 207/240 | 10/10 | 0/0.00 | 2.47/13.08 |

### Held-out

| Profile | CF 1.2 m | CF 2.2 m | Flow 1.2 m | Uni. passed | Lone passed | Pen./depth cm | Wall/cruise cm |
|---|---|---|---|---|---|---|---|
| released | 77/8/0 | 46/6/0 | 0.000 | 0/288 | 0/108 | 257/35.00 | 80.73/31.87 |
| grouped-wall | 201/9/0 | 240/0/12 | 0.679 | 264/288 | 108/108 | 0/0.00 | 2.47/13.13 |
| O1-0.05 | 206/5/0 | 240/0/12 | 0.634 | 264/288 | 108/108 | 0/0.00 | 2.49/13.08 |
| O1-0.15 | 209/5/0 | 240/0/12 | 0.655 | 264/288 | 108/108 | 0/0.00 | 2.52/13.67 |
| O1-0.30 | 209/5/0 | 240/0/12 | 0.654 | 264/288 | 108/108 | 0/0.00 | 2.58/14.80 |
| O2 | 88/11/0 | 240/0/12 | 1.007 | 207/288 | 108/108 | 0/0.00 | 2.47/13.13 |
| O3 | 204/6/0 | 240/0/12 | 0.659 | 264/288 | 108/108 | 0/0.00 | 2.47/13.13 |
| O4 | 189/3/0 | 240/0/12 | 0.679 | 264/288 | 108/108 | 0/0.00 | 2.47/13.13 |
| O1-0.05+O3 | 206/4/0 | 240/0/12 | 0.666 | 264/288 | 108/108 | 0/0.00 | 2.49/13.08 |
| O2+O3 | 172/0/0 | 240/0/12 | 0.516 | 251/288 | 108/108 | 0/0.00 | 2.47/13.13 |
| O2+O3+O4 | 148/5/0 | 240/0/12 | 0.516 | 251/288 | 108/108 | 0/0.00 | 2.47/13.13 |

### Dynamics and pedestrian overlap

| Split | Profile | Switches narrow/wide | Speed narrow/uni. | Crowd jitter | Cruise jitter | Uni. overlap % |
|---|---|---|---|---|---|---|
| Training | released | 3 / 7 | 0.511/0.308 | 192.7/276.5 | 1.0/3.1 | 9.80 |
| Training | grouped-wall | 7 / 2.5 | 0.628/0.603 | 194.4/278.3 | 3.8/1.5 | 4.40 |
| Training | O1-0.05 | 7.5 / 3.5 | 0.628/0.618 | 198.6/288.1 | 4.9/4.5 | 4.41 |
| Training | O1-0.15 | 7 / 4 | 0.630/0.617 | 192.9/283.5 | 12.2/12.5 | 4.37 |
| Training | O1-0.30 | 6.5 / 4 | 0.632/0.635 | 194.8/281.0 | 22.8/24.1 | 4.44 |
| Training | O2 | 6 / 5.5 | 0.559/0.531 | 398.8/679.3 | 3.8/1.5 | 5.91 |
| Training | O3 | 4 / 3 | 0.602/0.586 | 210.0/362.5 | 3.8/1.5 | 3.10 |
| Training | O4 | 7 / 2.5 | 0.632/0.603 | 194.4/278.3 | 3.8/1.5 | 4.40 |
| Training | O1-0.05+O3 | 5 / 3 | 0.594/0.586 | 212.8/351.0 | 4.9/4.5 | 3.10 |
| Training | O2+O3 | 4 / 7.5 | 0.500/0.595 | 360.2/617.6 | 3.8/1.5 | 2.39 |
| Training | O2+O3+O4 | 7 / 7.5 | 0.548/0.595 | 347.9/604.3 | 3.8/1.5 | 2.39 |
| Held-out | released | 1 / 1 | 0.341/0.312 | 204.3/280.2 | 4.1/10.3 | 10.23 |
| Held-out | grouped-wall | 8 / 4 | 0.574/0.638 | 193.7/275.3 | 3.8/1.4 | 4.42 |
| Held-out | O1-0.05 | 8 / 4.5 | 0.585/0.638 | 189.8/276.5 | 5.0/4.3 | 4.48 |
| Held-out | O1-0.15 | 7 / 4 | 0.591/0.639 | 194.7/284.6 | 11.5/12.2 | 4.41 |
| Held-out | O1-0.30 | 7.5 / 4 | 0.581/0.638 | 192.0/282.8 | 22.6/24.2 | 4.45 |
| Held-out | O2 | 2 / 9.5 | 0.422/0.544 | 426.3/671.0 | 3.8/1.4 | 5.92 |
| Held-out | O3 | 3 / 5.5 | 0.559/0.625 | 211.6/347.6 | 3.8/1.4 | 3.16 |
| Held-out | O4 | 7.5 / 4 | 0.600/0.638 | 193.7/275.3 | 3.8/1.4 | 4.42 |
| Held-out | O1-0.05+O3 | 4.5 / 4.5 | 0.565/0.624 | 214.2/363.5 | 5.0/4.3 | 3.11 |
| Held-out | O2+O3 | 4.5 / 8.5 | 0.479/0.605 | 351.8/615.3 | 3.8/1.4 | 2.30 |
| Held-out | O2+O3+O4 | 3.5 / 8.5 | 0.516/0.605 | 347.9/615.3 | 3.8/1.4 | 2.30 |

## Recommendation and costs

Keep the grouped wall-contact profile as the v2 development control. **Carry O3 forward as an opt-in contact candidate** for comparison with #10104 projection. Do not select any of the four as the successor crowd model on these fixtures. No treatment completed a held-out 1.2 m counterflow trial, and none of the 132 held-out unidirectional trial rates reached 1.42 persons/(m·s). All grouped-wall treatments retained all 108 held-out lone passes and zero penetrations beyond 1 mm. All completed the 2.2 m trials.

- **O1.** Keep 0.05 m/s² as an optional diagnostic perturbation for symmetry, with no change to the v2 profile. Alone it passed 206/240, versus 201/240 for grouped walls, and cut locks from 9/12 to 5/12. The larger doses passed three more walkers and had the same lock count. They raised steady lateral jitter from 1.4 to 12.2 and 24.2 mm/s, versus 4.3 mm/s at the lowest dose. The low dose plus O3 gave 206/240 with four locks and 0.666 unidirectional flow. It adds a deterministic random stream and a timestep-dependent perturbation.
- **O2.** Retain this implementation for diagnostics. The held-out 1.2 m flow rose in all twelve paired trials (median 1.007, range 0.829–1.215), while departures fell from 264 to 207. At 1.2 m counterflow every paired trial lost passages, totalling 88/240. Crowd lateral jitter rose from 275.3 to 671.0 mm/s. The TTC-only near-contact discontinuity and force cap warrant explicit validation if this hypothesis is revisited.
- **O3.** It reduced held-out unidirectional overlap from 4.42% to 3.16%, with unchanged departures and a lower median flow (0.659 versus 0.679). It passed 204/240 at 1.2 m with six locks. Seven paired trials gained passages, two tied and three lost. Crowd lateral jitter rose to 347.6 mm/s and steady cruise jitter matched the control. O3 adds pairwise computation and contact stiffness to calibrate. Pair overlaps remain, so the results do not settle #10101 item 1.
- **O4.** Leave it out of the v2 profile. Alone it cut narrow locks from nine to three while passing 12 fewer walkers. Its unidirectional trials match the grouped-wall control. Adding it to O2+O3 cut narrow passage from 172/240 to 148/240 and increased locks from zero to five. Median switches at 1.2 m were 8 for grouped walls, 7.5 for O4 alone and 3.5 for O2+O3+O4. The grouped control already shows repeated alternation. O4 requires a specified opening, persistent reservation state and active braking. These results establish neither a need for tactical yielding nor its ability to rescue this profile.
- **Zero locks can coexist with incomplete discharge.** O2+O3 had no 1.2 m locks and no complete trial. It cleared 172/240 walkers and its median unidirectional flow fell to 0.516. Late qualifying crossings satisfy the lock definition without clearing the queued crowd.

These are two cohorts of synthetic placements, with parameter choices held fixed through the geometry holdout. The flow estimate can reward clustered crossings in incomplete runs. The reference is unidirectional and supplies no target for counterflow switch counts. A joint contact and driving model fit and a matched empirical validation set are prerequisites for a v2 default decision. [v2 joint validation](https://github.com/ll7/robot_sf_ll7/issues/10578)

## Reproduction and verification

Run against the source in this draft PR with the benchmark dependencies installed. Supply a JSON development manifest with disjoint seed lists under `train` and `held-out`. The runner enforces the assigned band and rejects duplicates before generating placements.

```bash
for split in train held-out; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    uv run --extra benchmark python -m scripts.validation.compare_crowd_remedies \
      --development-manifest "$DEVELOPMENT_MANIFEST" --split "$split" \
      --output "$PRIVATE_RECEIPT_DIR/$split.json"
done
```

[Runner](../../../scripts/validation/compare_crowd_remedies.py) · [Development force factory](../../../scripts/validation/crowd_remedies.py) · [Regression tests](../../../tests/validation/test_crowd_remedies.py)

One full train-plus-holdout matrix took about 110 CPU seconds. Repeat timings, rounded across both splits, were about 8 s for grouped walls, 11 s for each O1 dose, 7 s for O2, 9 s for O3 and 9 s for O4. These times include trajectory recording and clearance analysis. They describe this small-crowd comparison. O2 replaces the original pair kernel, and O3 adds a second pair loop.

All 3,014 trial trajectory hashes and per-trial metrics matched across fresh-process runs. After the occupancy correction, both O4 variants and their shared control were repeated on both splits, yielding identical outputs. A full rerun on the corrected source matched both assembled receipts byte for byte. The run manifest, raw receipts, and CPU logs are retained with the lane. The published aggregates bind to the following SHA-256 digests.

| Record | SHA-256 |
|---|---|
| Development manifest | `f6dda0f2e6a72f02cfb65a42fffecc7974adcfab257949232f046570e1644951` |
| Training metrics | `5d859a49641f2d9b0bc31c32e49b05d0ef0c7c36dadfe71ea8c6fb20fc5e093d` |
| Held-out metrics | `231627a5efcdb985692ecfd0738b19961bc1e5385bb75ab4487a5106eefbc397` |

Both prescribed regression tests failed before implementation, on the missing seed response and the missing braking response. The extra occupancy witness failed on the initial yielding implementation and passed after the repair. Seventy-six focused tests, Ruff 0.17.1 and the scoped type check passed. The refactored measurement produced byte-identical legacy output on 48 parent/current records. With the opt-in absent, the 0.0.8 freeze and this branch produced identical wall force, combined force and state bytes on the two 1,000-step lone and two-person counterflow witnesses. The development arms are available only in the explicit validation runner. Independent model review and evidence admission are pending.
