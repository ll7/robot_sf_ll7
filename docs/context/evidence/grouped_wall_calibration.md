# Pedestrian wall-force calibration

Recommend the grouped, capped, short-range exponential with frictionless swept-disc contact as a **0.1.x opt-in development profile**. Keep the 0.2.0 default decision gated on pedestrian contact and joint crowd validation. The fit passed 12/12 at 1.2 m and 12/12 at each timestep at 1.0 m, had zero wall penetrations beyond 1 mm, and settled 2.47 cm from a solid wall. At 1.2 m, counterflow had 5/12 deadlocked trials and the separate unidirectional fixture discharged at 0.662 persons/(m·s), below its 1.77 reference. The capped inverse-power law passed no lone-walker trials in these geometries. [Parent comparison](https://github.com/ll7/robot_sf_ll7/pull/10590) · [Wall model specification](https://github.com/ll7/robot_sf_ll7/issues/10576)

## Premise and candidate design

The refreshed parent evidence confirms 0/30 lone walkers at 1.2 m for each of its five variants and 30/30 passage with walls disabled. Collinear union fixes split and overlap sensitivity. The original cap suppresses added force magnitude for aligned stacks, while splitting can still rotate its summed direction. The released calibration balances the lone walker's drive before the door. An existing stiff body-edge law outside the parent five can pass wider lone-walker tests, and here still allowed swept penetration. [Parent evidence](wall_force_comparison.md) · [Released screening result](https://github.com/ll7/robot_sf_ll7/issues/10061) · [Map audit](https://github.com/ll7/robot_sf_ll7/issues/10364)

The grouped law unions collinear intervals and evaluates the nearest finite boundary point per physical wall. It uses map polygon components and merges groups sharing a positive-length collinear interval, including coincident automatic bounds and polygon edges. Ungrouped input merges touching collinear segments. At equidistant points it uses canonical edge order. The cap scales the soft vector sum down to the largest single soft term and preserves its direction. Thus aligned stacks can be invariant while oblique stacks still alter the direction. Opposing walls can cancel. The optional direction weight is driven by the goal heading and weakens side and rear soft repulsion. Static force queries without headings use isotropic weights.

The fitted kernel is \(A[\exp(-\max(c,0)/B)-\exp(-C/B)]_+\), with body clearance \(c=d-r\), range \(B\), cutoff \(C\), and separate normal compression \(k[-c]_+\). Contact projection sweeps the disc before position integration, removes inward normal velocity at contact and retains tangent motion. It rechecks the straight trajectory chord when the internal step slides along a wall. The projected profile uses \(k=0\) because feasible integration does not need a compression penalty. Compression remains available for a force-only candidate. Projection requires a feasible initial disc, processes static boundary segments, and excludes the robot and other pedestrians. A contact step can check the wall geometry again as it slides, which adds geometry work per step.

### Literature targets and uncertainty

| Target | Reference and use |
|---|---|
| Short-range body-edge wall term | Helbing, Farkas and Vicsek (2000), eq. (3), give \([A\exp((r-d)/B)+k g(r-d)]n-\kappa g(r-d)(v\cdot t)t\), with \(g(x)=\max(x,0)\). Their panic model uses \(B=0.08\) m and \(A=2000\) N. The corresponding acceleration scale at 80 kg is 25 m/s². Use the structure and fit to normal walking in acceleration units. Cutoff, saturation of the exponential during overlap, and zero friction are design choices for this lane. [Primary paper, pp. 3–5](https://arxiv.org/pdf/cond-mat/0009448#page=4) |
| Close approach and ordinary wall clearance | Bosina et al. (2016), §4 and Figs. 4–6, observed few passes within 10 cm of a smooth ramp wall, a 10–40 cm transition, and an 18 cm effective-width reduction. At a busy 1.33 m bottleneck they observed people at the edge. The ramp used 5 cm bins and had occlusion farther from the wall. Use 10 cm as a soft reference for the near-wall route, with 10–18 cm as a diagnostic band. The 18 cm effective width is a population statistic. Use 0–5 cm for a deliberate approach as an engineering target. [Primary field study, pp. 22–24](https://ndl.ethernet.edu.et/bitstream/123456789/75186/1/128.pdf#page=35) |
| Unidirectional specific flow | Kretz et al. (2006), table 3, measured 0.47 s average headway at a 1.2 m opening with 0.40 m depth, about 1.77 persons/(m·s). The 0.26 s SD is headway dispersion, not uncertainty of the mean. Use 1.42–2.12 as a ±20% engineering band for the simplified setup. Seyfried et al. (2009), table 2, give 1.81–2.31 at 1.2 m for different group sizes and a 2.8 m long constriction. The training 1.1 m fixture uses 1.77 as a neighboring-width proxy. Initial density, pedestrian size, goal geometry and supply also differ. Neither paper gives a target for our counterflow. [Kretz, table 3](https://arxiv.org/pdf/physics/0610077#page=19) · [Seyfried, table 2](https://arxiv.org/pdf/physics/0702004#page=6) |

## Protocol

Use paired placements, a bounded parameter grid, and disjoint training and held-out geometries. The 48-point training screen tested amplitude 1.6–5.0 m/s², range 0.025–0.060 m and stiffness 0–500 s⁻² with the 0.20 m cutoff fixed. The penalty-only winner was \(A=5.0, B=0.060, k=0\). For projection, a 12-point screen held the selected stiffness fixed, narrowed to three profiles on the training lone passage, stationary stop, swept clearance and wall distance, then used the training clearance, approach and flow errors to select \(A=3.5, B=0.025, k=0\). Sum and cap comparisons share the same fitted kernel within each family. Directional rows use a side and rear weight of 0.45, increasing to 1 toward the wall. Held-out geometries did not feed selection.

Lone walkers use a 0.35 m radius, 0.65 m/s desired speed, 0.5 s relaxation, and 0.1 s steps unless noted. The 25 s transit horizon exceeds three times the unobstructed time to the opening. The forward goal is beyond whole-disc departure. Crowd trials use 1.30 m/s free speed and a 60 s horizon, with 20 counterflow walkers and 24 unidirectional walkers. A passage requires a directed interpolated crossing within the radius-adjusted gap and subsequent whole-disc departure through the far plane. A deadlock is an incomplete crowd trial with no qualifying crossing in its last 10 s. Completion must be assessed separately because a late crossing can coexist with incomplete passage. The flow measure divides \(N-1\) by the span between first and last qualifying centre crossings and the clear width, with zero used when fewer than two crossings qualify. It can overstate performance for incomplete discharge.

**Table keys.** Wall penetration counts distinct pedestrian-trials with a minimum swept body clearance below −1 mm. Worst depth is in cm. Stop counts blocked trials with no pass, upstream final position and mean speed under 0.05 m/s over the last 5 s. Wall and cruise are median final head-on clearance and near-wall route clearance. Flow is the median across paired trials in persons/(m·s). Each counterflow cell gives pedestrian passes / trials with deadlock. Split, duplicate and aligned stack are max force-vector deviations in m/s². The split probe subdivides one wall, the duplicate probe adds a collinear overlapping group, and the stack probe adds two aligned separate walls. Jitter is the maximum across trials of each trial's 95th percentile of half the absolute second difference of speed and lateral velocity, in mm/s per sample. It is a noise diagnostic that also responds to authentic braking and steering.

### Training Pareto comparison

Ten trials per fixture. Lone is 1.1 m and Stop is 0.62 m. Cruise is a 2.2 m corridor. Flow uses the 1.1 m unidirectional bottleneck. Counterflow columns are 1.4 and 1.8 m, each with 200 pedestrian opportunities.

| Candidate | Wall pen. / worst cm | Lone pass | Stop | Wall / cruise cm | Uni. flow | Counter pass / lock | Split / duplicate / stack | Speed / lateral jitter |
|---|---:|---|---:|---:|---:|---|---|---:|
| released | 229 / 35.00 | 0 | 10 | 80.73 / 71.61 | 0.000 | 156/0 · 200/0 | 9.372 / 4.763 / 7.556 | 201.3 / 274.4 |
| merged | 247 / 35.00 | 0 | 10 | 80.73 / 71.61 | 0.000 | 156/0 · 200/0 | ≤1e−12 / ≤1e−12 / 7.556 | 184.7 / 262.6 |
| nearest | 194 / 35.00 | 0 | 6 | 80.73 / 73.60 | 0.496 | 161/9 · 179/10 | ≤1e−12 / ≤1e−12 / ≤1e−12 | 172.2 / 270.5 |
| segment-cap | 251 / 35.00 | 0 | 10 | 80.73 / 71.61 | 0.388 | 168/1 · 198/2 | 1.025 / ≤1e−12 / ≤1e−12 | 106.2 / 149.5 |
| hm-1995 | 98 / 6.04 | 0 | 10 | 37.99 / 68.70 | 0.660 | 184/8 · 200/0 | ≤1e−12 / 7.993 / 8.098 | 168.6 / 265.1 |
| existing-stiff | 314 / 12.35 | 10 | 0 | 8.28 / 21.71 | 0.956 | 180/10 · 180/10 | ≤1e−12 / ≤1e−12 / ≤1e−12 | 259.4 / 313.1 |
| grouped-inverse-sum | 0 / 0.00 | 0 | 10 | 80.73 / 71.61 | 0.280 | 157/1 · 200/0 | ≤1e−12 / ≤1e−12 / 7.556 | 204.6 / 279.5 |
| grouped-inverse-cap | 0 / 0.00 | 0 | 10 | 80.73 / 71.61 | 0.307 | 164/0 · 200/0 | ≤1e−12 / ≤1e−12 / ≤1e−12 | 197.3 / 262.6 |
| exp-penalty-sum | 510 / 35.00 | 10 | 10 | 7.31 / 18.88 | 0.756 | 172/10 · 176/8 | ≤1e−12 / ≤1e−12 / 0.5468 | 185.9 / 256.8 |
| exp-penalty-cap | 510 / 35.00 | 10 | 10 | 7.31 / 18.88 | 0.756 | 170/10 · 175/6 | ≤1e−12 / ≤1e−12 / ≤1e−12 | 185.9 / 256.8 |
| exp-projection-sum | 0 / 0.00 | 10 | 10 | 2.47 / 13.09 | 1.004 | 181/9 · 186/6 | ≤1e−12 / ≤1e−12 / 0.03187 | 186.8 / 274.5 |
| exp-projection-cap | 0 / 0.00 | 10 | 10 | 2.47 / 13.09 | 1.004 | 180/10 · 189/4 | ≤1e−12 / ≤1e−12 / ≤1e−12 | 186.8 / 274.5 |
| exp-projection-sum-directional | 0 / 0.00 | 10 | 10 | 2.47 / 11.60 | 0.942 | 180/10 · 188/5 | ≤1e−12 / ≤1e−12 / 0.01434 | 187.6 / 275.7 |
| exp-projection-cap-directional | 0 / 0.00 | 10 | 10 | 2.47 / 11.60 | 0.942 | 180/9 · 189/5 | ≤1e−12 / ≤1e−12 / ≤1e−12 | 187.6 / 275.7 |

### Held-out Pareto comparison

Twelve trials per fixture. The Lone column orders 1.2 m, 1.0 m at 0.1 s, 1.0 m at 0.05 s, 0.80 m, 0.751 m, 0.750 m, 0.749 m, corner and L-junction. The last two count route completions. Stop is 0.65 m and cruise is a 1.35 m corridor. Flow uses the 1.2 m unidirectional bottleneck. Counterflow columns are 1.2 and 2.2 m, each with 240 pedestrian opportunities. The 0.749 and 0.750 m trials probe the specification threshold and remain wider than the disc.

| Candidate | Wall pen. / worst cm | Lone pass | Stop | Wall / cruise cm | Uni. flow | Counter pass / lock | Split / duplicate / stack | Speed / lateral jitter |
|---|---:|---|---:|---:|---:|---|---|---:|
| released | 256 / 35.00 | 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 | 12 | 80.73 / 31.86 | 0.000 | 76/7 · 52/4 | 7.671 / 3.943 / 6.19 | 210.3 / 287.5 |
| merged | 277 / 35.00 | 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 | 12 | 80.73 / 31.86 | 0.000 | 76/7 · 79/3 | ≤1e−12 / ≤1e−12 / 6.19 | 177.4 / 269.1 |
| nearest | 225 / 35.00 | 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 12 | 2 | 80.73 / 30.07 | 0.537 | 191/1 · 240/0 | ≤1e−12 / ≤1e−12 / ≤1e−12 | 277.2 / 316.8 |
| segment-cap | 255 / 35.00 | 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 | 12 | 80.73 / 31.86 | 0.439 | 125/2 · 240/0 | 0.7715 / ≤1e−12 / ≤1e−12 | 107.2 / 164.5 |
| hm-1995 | 109 / 7.48 | 0 / 0 / 0 / 0 / 0 / 0 / 0 / 12 / 12 | 12 | 37.99 / 32.13 | 0.761 | 198/7 · 240/0 | ≤1e−12 / 4.516 / 4.575 | 171.2 / 264.0 |
| existing-stiff | 396 / 13.49 | 12 / 12 / 12 / 12 / 0 / 0 / 0 / 12 / 12 | 0 | 8.28 / 21.65 | 0.686 | 196/10 · 240/0 | ≤1e−12 / ≤1e−12 / ≤1e−12 | 268.0 / 1084.5 |
| grouped-inverse-sum | 0 / 0.00 | 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 2 | 12 | 80.73 / 31.86 | 0.304 | 81/6 · 192/12 | ≤1e−12 / ≤1e−12 / 6.19 | 197.8 / 267.3 |
| grouped-inverse-cap | 0 / 0.00 | 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 2 | 12 | 80.73 / 31.86 | 0.295 | 127/1 · 192/12 | ≤1e−12 / ≤1e−12 / ≤1e−12 | 190.7 / 267.8 |
| exp-penalty-sum | 618 / 35.00 | 12 / 12 / 12 / 12 / 12 / 12 / 12 / 12 / 12 | 12 | 7.31 / 18.88 | 0.451 | 193/6 · 231/7 | ≤1e−12 / ≤1e−12 / ≤1e−12 | 177.3 / 265.1 |
| exp-penalty-cap | 617 / 35.00 | 12 / 12 / 12 / 12 / 12 / 12 / 12 / 12 / 12 | 12 | 7.31 / 18.88 | 0.451 | 191/6 · 231/7 | ≤1e−12 / ≤1e−12 / ≤1e−12 | 177.3 / 264.4 |
| exp-projection-sum | 0 / 0.00 | 12 / 12 / 12 / 12 / 12 / 12 / 12 / 12 / 12 | 12 | 2.47 / 13.09 | 0.662 | 205/8 · 240/0 | ≤1e−12 / ≤1e−12 / ≤1e−12 | 194.7 / 289.1 |
| exp-projection-cap | 0 / 0.00 | 12 / 12 / 12 / 12 / 12 / 12 / 12 / 12 / 12 | 12 | 2.47 / 13.09 | 0.662 | 207/5 · 240/0 | ≤1e−12 / ≤1e−12 / ≤1e−12 | 194.7 / 289.1 |
| exp-projection-sum-directional | 0 / 0.00 | 12 / 12 / 12 / 12 / 12 / 12 / 12 / 12 / 12 | 12 | 2.47 / 11.60 | 0.621 | 204/7 · 240/0 | ≤1e−12 / ≤1e−12 / ≤1e−12 | 188.8 / 277.2 |
| exp-projection-cap-directional | 0 / 0.00 | 12 / 12 / 12 / 12 / 12 / 12 / 12 / 12 / 12 | 12 | 2.47 / 11.60 | 0.621 | 202/8 · 240/0 | ≤1e−12 / ≤1e−12 / ≤1e−12 | 188.8 / 277.2 |

## Interpretation and remaining gates

- **Contact and clearance.** Capped projection stopped in all blocked trials, with median centres 21.1 cm and 18.6 cm upstream in training and holdout. The body can enter the recess of an impassable opening without crossing. At the full wall it touched within measured tolerance during braking, then settled at 2.47 cm. The near-wall route passed at 13.09 cm median. Penalty-only candidates passed the lone doors but had over 600 swept penetrations each in the held-out matrix. Existing stiff repulsion also penetrated and sometimes oscillated. Hard contact decoupled clearance from braking.
- **Aggregation.** The capped fitted profile was byte-identical across its plain, split and aligned-stack corridor trajectories in all 12 held-out placements. The plain sum changed all 12 stack trajectories. In its training oblique probe the cap still changed the force vector by up to 0.00183 m/s². That is a geometry-dependent steering effect, so the stack claim covers aligned shadow walls. Independent physical walls retain distinct terms with the sum. The held-out sum passed 205/240 at 1.2 m with eight deadlocks, versus 207/240 with five for cap. Direction weighting moved the corridor clearance closer to 10 cm and reduced unidirectional flow to 0.621, without a clear counterflow gain.
- **Crowd flow.** Capped projection completed all 12 trials at 2.2 m and zero full trials at 1.2 m, although seven of those narrow trials had a late crossing. Held-out unidirectional flow was 0.662, with trial range 0.622–0.701 and 264/288 qualifying departures. The train median was 1.004, with range 0.354–1.096. About 4.35% of unidirectional pedestrian pair-steps in holdout overlapped with the capped law. Specific flow, pair overlap, and incomplete discharge remain reasons to rerun after #10101 item 1 adds pedestrian contact.
- **Noise and repeats.** In the plain near-wall corridor, the fitted cap's worst P95 speed/lateral jitter was 3.81/1.49 mm/s in training and 3.81/1.47 mm/s in holdout. Contact and near-wall cruising were stable. The table shows higher crowd/route transients, including greater maximum jitter than the original segment cap, so there is no universal noise improvement. Two fresh-process placements per candidate, geometry and split matched all 672 trajectory hashes and per-trial metrics, plus force probes.
- **Forward-drive bound.** For straight zero-depth jambs and parallel approaches with at least 25 mm lateral clearance from each jamb, the outward normal component against travel is \(x/\sqrt{x^2+y^2}\) where \(y\ge r+0.025\). Bound the exponential at each interval's near edge and the increasing normal component at its far edge, then double the worst single-jamb bound. Across the continuous supported approaches this gives ≤0.398 m/s² against ≥1.30 m/s² of stationary goal drive at desired speeds from 0.65 to 1.30 m/s and \(\tau=0.5\) s. The moving net drive can be zero at free speed. At 0.15 m upstream of a 0.751 m door, the measured goal drive was 0.000 and the capped wall opposed travel by 0.294 m/s². The global positive net-drive inequality in WP3 fails there. The result supports measured passage, plus a bounded stationary anti-stall margin. The wider rectangular and off-centre fixtures are empirical checks. The downstream goal and jamb-free controls both cleared the disc. The exit-plane goal and closed wall controls did not.
- **Recorded contact path.** A high-speed two-wall regression initially produced a 4.28 cm penetration in the straight chord between output positions even though the simulator slid around the obstruction internally. After checking that chord, none of 51,890 independently swept feasible stress steps exceeded the 1 mm tolerance. The full planned calibration receipt and the forward traces were byte-identical across that correction.
- **Release effect.** Changing the default would change the physics behind the thesis and require regenerating all reported numbers. Keep the thesis on 0.0.8. For 0.2.0, re-evaluate sum and cap after adding pedestrian contact and validating against representative geometries and matched throughput and counterflow inputs. The default selector and the 0.0.8 release trajectory witnesses retain byte parity.

### Example straight approach trace

The 0.751 m centred approach with capped projection, sampled from the 0.1 s trace. Drive and wall are signed accelerations along travel.

| x from door (m) | Forward speed (m/s) | Goal drive (m/s²) | Wall term (m/s²) |
|---:|---:|---:|---:|
| -0.510 | 0.650 | 0.000 | 0.000 |
| -0.250 | 0.649 | 0.003 | -0.060 |
| -0.123 | 0.625 | 0.050 | -0.357 |
| -0.064 | 0.594 | 0.112 | -0.341 |
| -0.007 | 0.571 | 0.158 | -0.046 |
| 0.179 | 0.650 | 0.000 | 0.214 |

## Selection and reproduction

Use the following simulator settings with pedestrian obstacle forces enabled. The ordinary social-force integrator supports projection. The experimental HSFM integrators can use the force-only profile through an explicit projection setting.

```yaml
simulation_config:
  obstacle_force_law: grouped_wall_v1
  grouped_wall:
    kernel: exponential
    aggregation: cap
    amplitude: 3.5
    decay_m: 0.025
    cutoff_m: 0.20
    stiffness: 0.0
    side_weight: 1.0
    project_contact: true
```

[Calibration runner](../../../scripts/validation/calibrate_grouped_walls.py). Use a separately authorized private manifest with the allowed interval and disjoint training and geometry-holdout lists. The raw receipts stay private. The final fit and full comparison took roughly four CPU minutes. The repeat and force traces use the fitted receipt.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  uv run --extra benchmark python scripts/validation/calibrate_grouped_walls.py \
  --development-manifest "$DEVELOPMENT_MANIFEST" --output "$PRIVATE_RECEIPT"
```
