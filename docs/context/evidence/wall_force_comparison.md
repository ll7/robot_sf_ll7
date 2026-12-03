# Pedestrian wall-force comparison

<!-- AI-GENERATED - NEEDS-REVIEW -->

**Recommendation for 0.1.x:** offer `merged_collinear_segments_v1` for the geometry fix in #10364. It removed the effect of segment splitting and overlap while preserving the sum from distinct parallel walls. Its door results matched legacy in this fixture, where the jambs already had one segment each. The 1.2 m lone-walker stand-off in #10061 remains. Wall range, strength, and physical contact still need calibration and validation under the v2 work package. [Release audit](https://github.com/ll7/robot_sf_ll7/issues/10364) · [Lone-walker stand-off](https://github.com/ll7/robot_sf_ll7/issues/10061) · [Opt-in plan](https://github.com/ll7/robot_sf_ll7/issues/10101) · [v2 wall specification](https://github.com/ll7/robot_sf_ll7/issues/10576)

## Published wall terms and implementation history

- **Helbing and Molnár (1995).** For each border \(B\), let \(q_B\) be its nearest point, \(d_B = \lVert p-q_B\rVert\), and \(n_B=(p-q_B)/d_B\). Equation (5) gives the negative gradient of a decreasing potential in \(d_B\). In the simulations, equation (13) uses \(U_B(d_B)=U_B^0 e^{-d_B/R}\), giving \(F_B=(U_B^0/R)e^{-d_B/R} n_B\) for \(d_B>0\). Their simulation uses \(U_B^0=10\,\mathrm{m^2/s^2}\) and \(R=0.2\,\mathrm m\). Equation (9) sums the border terms. See PDF pp. 5–8. [Full text, eqs. (5), (9), (13)](https://arxiv.org/pdf/cond-mat/9805244#page=5)
- **Helbing, Farkas and Vicsek (2000).** Put \(g(x)=\max(x,0)\). For each wall \(W\), equation (3) gives \(F_{iW}=[A_i\exp((r_i-d_{iW})/B_i)+k g(r_i-d_{iW})] n_{iW}-\kappa g(r_i-d_{iW})(v_i\cdot t_{iW})t_{iW}\). The normal and tangent are those of the wall, and \(d_{iW}\) is the distance from the pedestrian centre to it. The exponential models repulsion, and the two terms containing \(g\) model compression and sliding friction on contact. Equation (1) sums over walls. See PDF pp. 3–4. [Full text, eqs. (1) and (3)](https://arxiv.org/pdf/cond-mat/0009448#page=3)
- **Upstream PySocialForce at the fork point.** The first fork commit `1c947584d` has parent `ef73b94b`, which is also the merge base with the later upstream 1.1.2 import `8c81cd1e`. At the fork point, `pysocialforce/scene.py:137-151` samples each supplied segment into its own array of points. `pysocialforce/potentials.py:82-120` picks the closest **sample** in each array and forward-differences the exponential potential. `pysocialforce/forces.py:82-93` sums those forces, and `pysocialforce/utils/default.toml:54-57` sets factor 1, \(U^0=10\), and \(R=0.2\). A split into several stored segment arrays still introduces extra terms. [Fork commit](https://github.com/ll7/robot_sf_ll7/commit/1c947584d) · [Scene](https://github.com/Bonifatius94/PySocialForce/blob/ef73b94bfea23573d781270d5e615538df6fc4cd/pysocialforce/scene.py#L137-L151) · [Potential](https://github.com/Bonifatius94/PySocialForce/blob/ef73b94bfea23573d781270d5e615538df6fc4cd/pysocialforce/potentials.py#L82-L120) · [Force](https://github.com/Bonifatius94/PySocialForce/blob/ef73b94bfea23573d781270d5e615538df6fc4cd/pysocialforce/forces.py#L82-L93) · [Defaults](https://github.com/Bonifatius94/PySocialForce/blob/ef73b94bfea23573d781270d5e615538df6fc4cd/pysocialforce/utils/default.toml#L54-L57)
- **Released fast-pysf.** The vendored fork resolves exact finite-segment projections or endpoints and sums a shifted inverse-power gradient over stored segments. At released settings on an unobstructed straight segment the normal magnitude is \(10d/(d+0.57)^4\). Two segments with the same projection each add the same term. The release audit reported collinear overlaps in all 33 maps, often from automatic map bounds coinciding with SVG obstacles. [0.0.8 sum, `forces.py:488-514`](https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/fast-pysf/pysocialforce/forces.py#L488-L514) · [0.0.8 projection, `forces.py:583-617`](https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/fast-pysf/pysocialforce/forces.py#L583-L617) · [0.0.8 potential gradient, `forces.py:800-818`](https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/fast-pysf/pysocialforce/forces.py#L800-L818) · [Map audit](https://github.com/ll7/robot_sf_ll7/issues/10364)

The papers provide a sum over physical borders or walls, with no division by their count or magnitude cap. Dividing by the stored segment count would make a nearby force depend on how many other segments the map contains. A cap retains the vector direction, including spurious lateral components from split endpoints. Even after capping, the strongest single wall term can balance the available forward drive.

## Variants and force probes

Select a law with `simulation_config.obstacle_force_law`, or with `SimulatorConfig.obstacle_force_config.law_version` in direct fast-pysf use. The first four variants share the released per-segment kernel and calibration. The last uses the 1995 potential and its published decay and potential scale. Each polygon component supplies one term using the nearest point of its exterior or hole boundaries. Flat input uses one segment per border unless the caller supplies groups. Equal-distance ties keep the first stored edge. The 1995 option defines a zero term at exact coincidence, where its radial direction is undefined. It implements the 1995 social repulsion. The 2000 compression and friction terms are outside the comparison.

Force values are in m/s². Maximum split and overlap deviations are vector norms over 450 probes, including a junction and off-junction positions. Stack columns give the normal component at distances 0.50, 0.80 and 1.10 m from parallel walls all on the same side. The last column probes two opposing walls at equal distance. Invariance uses a tolerance of \(10^{-12}\) m/s².

| Variant / selector | Invariant | Max split / overlap deviation | Single wall | Two / three stacked walls | Equal opposing walls |
|---|---|---:|---:|---:|---:|
| A · `legacy_shifted_gradient_v1` | No | 5.300 / 9.943 | 3.814 | 6.085 / 7.500 | 0 |
| B · `merged_collinear_segments_v1` | Yes | ≤ 1e-12 / ≤ 1e-12 | 3.814 | 6.085 / 7.500 | 0 |
| C · `nearest_wall_point_v1` | Yes | ≤ 1e-12 / ≤ 1e-12 | 3.814 | 3.814 / 3.814 | 3.814 |
| D · `capped_segment_sum_v1` | No | 2.077 / 1.897 | 3.814 | 3.814 / 3.814 | 0 |
| E · `helbing_molnar_1995_border_v1` | Yes, with grouped borders | ≤ 1e-12 / ≤ 1e-12 | 4.104 | 5.020 / 5.224 | 0 |

B unions touching or overlapping intervals when the force geometry loads, with a 1 nm numerical tolerance. C discards competing wall terms and pushes to one side in the symmetric two-wall test. E sums distinct borders. Splitting flat input adds borders and can change the force. Robot SF treats each map bound as a separate one-segment border, so an SVG edge that overlaps the bound can still contribute independently. [Bound/SVG overlap audit](https://github.com/ll7/robot_sf_ll7/issues/10364) B is the smallest change that removes the observed geometry artifact and retains symmetric repulsion.

## Doorway diagnostics

Each case and variant used 30 paired trials from the reserved development band. The fixture had a 5 m wide corridor, a zero-thickness screen with two jambs, a 0.35 m radius, 0.65 m/s nominal free speed, 0.5 s relaxation time and 0.1 s steps. The lone walker started on the centreline about 4.5 m upstream. Counterflow used ten walkers per direction on a jittered lattice and downstream goals. The 100 s observation window and the same initial conditions applied to every law.

A passage requires a directed, interpolated centre crossing within the radius-adjusted gap, followed by full-body clearance of the door plane before recrossing. Passage time is the median seconds from trial start among passages. A stationary stall is an agent that did not pass, ended within 2 m upstream, and averaged under 0.05 m/s in the last 10 s. Other non-passages are reported as timeouts. Specific flow units are persons/(m·s). Window flow is the mean unique passages divided by width and 100 s. Crossing-span flow is the median trial value of \((N-1)/(w(t_{last}-t_{first}))\) based on qualifying centre crossings. The parenthesis gives the number of trials with a defined span. These are transient results from finite groups.

| Door case | Variant | Pass / stall / other | Median passage s | Window specific flow | Crossing-span specific flow |
|---|---|---:|---:|---:|---:|
| Lone 1.2 m | A legacy | 0 / 30 / 0 | – | 0 | – |
| Lone 1.2 m | B merged | 0 / 30 / 0 | – | 0 | – |
| Lone 1.2 m | C nearest | 0 / 0 / 30 | – | 0 | – |
| Lone 1.2 m | D capped | 0 / 30 / 0 | – | 0 | – |
| Lone 1.2 m | E 1995 per border | 0 / 30 / 0 | – | 0 | – |
| Counterflow 1.2 m | A legacy | 0 / 4 / 596 | – | 0 | – |
| Counterflow 1.2 m | B merged | 0 / 4 / 596 | – | 0 | – |
| Counterflow 1.2 m | C nearest | 345 / 38 / 217 | 40.37 | 0.0958 | 0.1076 (30) |
| Counterflow 1.2 m | D capped | 18 / 0 / 582 | 74.78 | 0.0050 | 0.0509 (4) |
| Counterflow 1.2 m | E 1995 per border | 314 / 14 / 272 | 45.11 | 0.0872 | 0.0950 (30) |
| Counterflow 2.2 m | A legacy | 536 / 12 / 52 | 40.45 | 0.0812 | 0.0883 (30) |
| Counterflow 2.2 m | B merged | 536 / 12 / 52 | 40.45 | 0.0812 | 0.0883 (30) |
| Counterflow 2.2 m | C nearest | 600 / 0 / 0 | 30.97 | 0.0909 | 0.1176 (30) |
| Counterflow 2.2 m | D capped | 569 / 4 / 27 | 39.33 | 0.0862 | 0.0936 (30) |
| Counterflow 2.2 m | E 1995 per border | 600 / 0 / 0 | 23.70 | 0.0909 | 0.1744 (30) |

Lone-walker median final distances upstream were 1.511, 1.511, 0.825, 0.990 and 0.496 m for A–E. C timed out with residual motion. Removing the walls passed 30/30 times with a 7.64 s median. No sampled wall penetrations were observed in the study. Continuous contact, pedestrian overlap and transfer to other maps were outside this diagnostic. C and E substantially improved narrow-door counterflow, but every law still failed the lone-walker case. E changes the potential as well as aggregation, so its gains cannot be attributed to polygon grouping alone.

For a **1.2 m** unidirectional door, Kretz et al. (2006), table 3, give a 0.47 s average headway, equivalent to about **1.77 persons/(m·s)**. Seyfried et al. (2009), table 2, report **1.81–2.31 persons/(m·s)** at 1.2 m across group sizes. For context at **2.2 m**, Liao et al. (2014), §3, report a cross-study trend near **1.9 persons/(m·s)** over 0.6–2.5 m for normal unidirectional bottleneck walking. The largest observed crossing-span medians here were **0.108** and **0.174** at the two widths. Those are roughly 6% and 9% of the respective literature references. The literature measures unidirectional discharge under different approach densities and geometries. The finite counterflow fixtures support a comparison between wall variants, while calibration against empirical capacity requires matched direction mix, supply, dimensions, and measurement windows. [Kretz et al., table 3](https://arxiv.org/pdf/physics/0610077#page=19) · [Seyfried et al., table 2](https://arxiv.org/pdf/physics/0702004#page=6) · [Liao et al., Fig. 6 and §3](https://www.researchgate.net/publication/275532668_Experimental_Study_on_Pedestrian_Flow_through_Wide_Bottleneck)

## Verification and provenance

- The pre-change split and overlap test failed with a maximum component error of 8.245 m/s². Its opt-in regression passes alongside the legacy, cap, stacked-wall, and multipolygon query tests.
- A detached 0.0.8 checkout and the branch produced byte-identical combined forces and pedestrian states over 1,000 steps each for fixed lone and two-person counterflow witnesses with the selector omitted. This is a focused runtime parity check. No released assets or release refs were edited.
- The [comparison runner](../../../scripts/validation/compare_pedestrian_wall_laws.py) produced byte-identical receipts in two fresh local processes, including SHA-256 digests of all 450 trajectories and 30 no-wall controls. Python 3.12.3, NumPy 2.4.6 and Numba 0.67.0 were used with single-thread settings. The manifest and raw receipts are retained privately.
- This is development-only evidence. The available v2 wall specification calls for a short-range body-edge law, joint calibration, physical contact and a forward-drive bound throughout the approach. Those remain the route to a passage claim. [v2 WP3](https://github.com/ll7/robot_sf_ll7/issues/10576)

Supply a JSON list of unique integers from `robot_sf.benchmark.seed_bands.DEV_SEEDS`. The tables use the full band in its defined order.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  uv run --extra benchmark python scripts/validation/compare_pedestrian_wall_laws.py \
  --development-seed-file "$DEVELOPMENT_MANIFEST" --output "$PRIVATE_RECEIPT"
```
