# Hybrid pedestrian modelling research specification

## Research question and comparators

Can a small, CPU-executable learned component improve closed-loop pedestrian trajectories over
both calibrated social-force comparators on unseen experiments, produce stronger or equivalent
crowd-pattern diagnostics, and preserve human–robot interaction realism? Each pedestrian remains
an agent with its own state and goal. The simulator advances all agents jointly using explicit
force terms and a numerical integrator. Success requires all three evaluation blocks below.

[Issue #10554](https://github.com/ll7/robot_sf_ll7/issues/10554) concerns an opt-in development
profile. [PR #10550](https://github.com/ll7/robot_sf_ll7/pull/10550) measures the 0.0.8 plant.
[PR #10556](https://github.com/ll7/robot_sf_ll7/pull/10556) found that no tested setting met all five
inherited diagnostic criteria. It used the same development roster for screening and selection.
Its faster bottleneck setting is a diagnostic stress test. There is no accepted, trajectory-calibrated
SFM or HSFM profile in that evidence. At specification time both revised PR heads await independent
review. For reproducible protocol inputs, pin #10550 at `b5f454ea6f59eebf17c5b66c57d6ea14b57803b8`
and #10556 at `53aa0009dd0be05b0bef5d68ac362c6ec55fe3d6`. Treat their measurements as development
context. Read the [#10550 review](https://github.com/ll7/robot_sf_ll7/pull/10550#issuecomment-7341083794)
and the [#10556 review](https://github.com/ll7/robot_sf_ll7/pull/10556#issuecomment-7341793175).

| Arm | Definition and role |
| --- | --- |
| R0 | Historical 0.0.8 plant at `373dbfde4f39667cf9e8732dabe7df5118bdeab1` with published settings. Replay the five historical diagnostics in isolation for continuity. Cite its version separately. |
| B0 | `social_force_default` at the frozen development base with unmodified force, speed and integrator settings. Run every evaluation block. For replay, inject the same initial state and causal route inputs as every other development arm. |
| B1 | Globally calibrated development SFM. Fit the desired-force relaxation time, pedestrian social strength, range and relative-velocity weight, obstacle strength and the free-speed multiplier. |
| B2 | Globally calibrated development `hsfm_total_force_v1`. Use the same search space, objective and budget as B1. Keep the existing headed integration and record that specific variant. |

Use base-relative bounds `[0.5, 2.0]` for force strengths and range, `[0.5, 1.5]` for relative-velocity
weight, and `[0.7, 1.5]` for the free-speed multiplier. Use `0.25–1.00 s` for relaxation. The enabled
research speed hook must apply the multiplier to the native free-speed input at both initialization
and respawn. Multiply the native cap by the same factor. The common-drive experiment alone
uses a shared explicit override for both drive and cap, including for its B0 diagnostic arm. Freeze timestep, kernel versions,
collision radii, group forces, goal tolerances, spawn policy and robot response settings across
matched comparisons. Keep a second, common-drive pattern comparison with identical speed inputs
and caps for all development arms. Use the best-validating B1/B2 for the parameter and kernel
candidates, with ties going to B1. The residual uses B1. Test all candidates against B0, B1 and B2
on identical inputs. Keep speed changes and collision-disc re-scoring visible in the results.

## Decision rules

All numeric cutoffs below are proposed study decision margins. Freeze them, the exact base SHA,
rosters, code, exclusions and score definitions before opening the test data. Report paired estimates,
pointwise 95% intervals and per-cell counts for every arm. For admission of up to three candidate
families, use one-sided 98.33% bounds (`1 − 0.05/3`) for all threshold and noninferiority decisions.
Each family's decision is the intersection of its required tests. Individual exploratory claims carry
pointwise intervals and their scope. Aggregate trajectories within a trial, trials within an independent
experimental block, and blocks equally within each named dataset. Resample paired independent
blocks with replacement (10,000 replicates, stratified by dataset), and paired episodes for simulations.
Use Wilson bounds for single-arm binary hit rates and a paired score interval for simulated binary
risk differences, including zero-discordance cases. For empirical contrasts with fewer than ten
independent blocks, also require a paired Student bound on block means with the same confidence
level, stratified by dataset or robot mode as applicable. A bound that cannot be computed leaves
the gate inconclusive. For a strict improvement use a bound excluding
zero. For noninferiority the entire relevant bound must satisfy the margin. A missing, invalid, or
unresolved required endpoint yields an inconclusive gate. Publish attrition and denominators by arm.

### Five pedestrian pattern diagnostics

Replay the exact #10550 cells and cutoffs as a legacy diagnostic table and publish the #10556
comparison as development context. For the prospective gate use a new matched roster with 120
independent episodes per simulation cell, plus matched controls. Preserve the #10550 geometry for
head-on, exit, lanes and circulation and use the explicitly defined additions below. Estimate all
prospective comparisons against each of B0/B1/B2. The historical table uses the original pointwise
verdicts. The prospective gates must all pass, and at least one of density band error, head-on joint
success or lane purity must improve over each of B0/B1/B2 on the common-drive roster. Use a bound
excluding zero for that predeclared contrast and a Bonferroni correction across the three eligible
improvement endpoints within a candidate family (`1 − 0.05/9` bounds for that contrast). Band error
is the mean distance in m/s to the nearest supported band edge, zero inside the band.

| Diagnostic | Prospective acceptance and reviewer caveat |
| --- | --- |
| Speed–density relation | Use a periodic straight corridor at 0.50, 1.25, 1.75 and 2.50 people/m², with at least 40 s warm-up and two following 20 s windows. Use a 40 m loop of width 2 m and periodic neighbour distances. Require absolute window-to-window density drift ≤ 0.05 people/m² and speed drift ≤ 0.03 m/s at each density, a lower bound ≥ 0.10 m/s for the 0.50-to-2.50 endpoint speed drop, and band error ≤ 0.05 m/s with no increase > 0.02 m/s versus each baseline. Evaluate band error on the three in-domain cells using the #10550 inversion and the Seyfried fit domain. Require the drift and endpoint-drop tests also with common drive. Record absolute speed, `v/v0` with `v0` the actual desired drive, cap-hit fraction and the Weidmann comparison in the legacy replay. The open corridor can drift, and the 0.0.8 cap limits absolute speed. Out-of-domain cells receive no Seyfried verdict. |
| Head-on encounters | For offsets 0.15, 0.30, 0.45 and 0.60 m, balance both signs prospectively. Require lower bound ≥ 0.80 in every nonzero cell for joint pass, departure, no wall exit, mean deflection ≥ 0.10 m, signed passing gap ≥ initial absolute gap + 0.10 m, and interpolated closest centre distance ≥ 0.80 m. The joint rate may fall at most 5 percentage points below each baseline. Require pass-and-departure lower bound ≥ 0.90 in all five cells. At zero offset use the same 0.80 m clearance with lower bound ≥ 0.80 and omit the undefined side test. Report approach gaps at 11, 6 and 3 m, crossover and overlap under both 0.80 m collision and 0.70 m force conventions. Keep both radii fixed. Deflection can arise from lateral attraction and side swapping. The discs are simulation conventions. |
| Exit front | Use the #10550 event (density ratio ≥ 2.0 and ≥ 50% of late frames curved with both shoulders ≥ 0.20 m behind the centre). Require lower hit bounds ≥ 0.60 at each of 1.2, 1.8 and 2.4 m, and a drop of at most 10 percentage points versus each baseline at these widths. At 2.4 m each matched jamb-free or pedestrian-force-off control must have upper hit bound ≤ 0.10. Report the 0.8 m hit rate, upstream gap and directed aperture passages separately. Check a downstream-goal sensitivity with a waypoint 3 m beyond the plane and report it separately. The detector measures a convex upstream front, and the original goal on the aperture plane limits throughput interpretation. |
| Bidirectional segregation | In all four #10550 corridors use moving, spatially overlapping streams and six-band purity. Require at least 90% of runs to supply ≥ 1 s of overlap, purity lower bound ≥ 0.45 and paired increase over the arm's force-off null ≥ 0.15. Purity may fall at most 0.05 versus each baseline in jointly eligible pairs, with eligibility reported for each arm. Disable the learned pair contribution together with the native ped–ped term in force-off controls. Report `abs(corr(direction,y))` and the original 0.50 cut. Explicit symmetric three-lane and straight null controls must distinguish purity from the two-sided index. The repository cut misses symmetric lanes and the scene is a finite pass. |
| Orthogonal crossing | Retain #10550's four-quadrant circulation screen (coherence ≥ 0.15 for ≥ 2 s). Require hit upper bound ≤ 0.10 among eligible episodes and eligibility lower bound ≥ 0.80. Across all paired episodes, the rate of either a hit or no eligible window may rise at most 5 percentage points versus each baseline. Run straight, stripe and rigid-rotation controls and require all constructed ±0.20 rad/s controls at radius near 1 m to fire, and straight and ±0.15 rad/s controls to stay below the cut at released speed. Use the original normalizer for the historical replay and a native per-agent-cap mean fixed at episode start for the prospective screen, with matched control trajectories at that cap. For the expected pattern, use the Mullick edge-cutting method on runs where each stream's centroid passes the other stream's entry-to-exit midline. Require the lower bound on the share of all episodes with stripes to be ≥ 0.60 and a drop ≤ 10 percentage points versus each baseline. An episode qualifies if at maximum stream overlap ≥ 50% of each cohort belongs to multi-person stripes identified by edge-cutting, with ≥ 3 stripe centroids alternating by stream when projected on the incoming bisector. Require the median unoriented stripe axis to be within 20° of perpendicular to that bisector, modulo 180°. Require ≥ 90% fixture classification on 40 frozen controls, half synthetic stripes and half negatives comprising shuffled labels, straight superposition and whole-stream bypass. An ineligible run fails the stripe gate and is counted separately for circulation. The circulation threshold is study-defined. Stripes are the expected physics in this geometry. |

For density use native wall forces on the straight walls and periodic displacement for every pair
term. Validate seam invariance on a translated periodic fixture before measuring. For common-drive
pattern tests use free speed 1.34 m/s and cap 1.55 m/s for every arm. Route the explicit drive
to `DesiredForce` and the cap to the selected integrator on this diagnostic path. Apply the density, head-on, exit,
lanes and crossing gates to the candidate's deployed drive on the prospective roster. Pair each
control with its parent cell's initial states. Archive legacy values even when a prospective gate
has stronger requirements. Report each diagnostic by its operational definition and uncertainty.

### Held-out trajectories

At each forecast origin initialize all in-view agents with 2.0 s of causal observations. Estimate
velocity by ordinary least squares over the last 0.4 s of observed positions. For each arm use
the median observed speed over the 2.0 s history, clipped to `[0.30, 1.60]` m/s, as the same
spawn-speed input to the native free-speed rule, separately from the initial velocity vector.
Roll the full scene forward for 4.0 s at `dt = 0.1 s` using the pinned plant force path and no crowd state correction.
Initialize at one origin every 2.0 s on the recording clock, and score at 1, 2 and 4 s. The primary
ADE is mean Euclidean error in metres at all 40 future ticks. Primary FDE is error at tick 40.
The target receives a paired score only with complete reference coverage for that horizon. Context
agents present at the origin stay in the rollout until a mapped exit or horizon, and unseen arrivals
are counted as a dataset limitation. Use exact same origin manifest for all arms. Retain every
predicted target position through the horizon, including ordinary goal stops. Treat any non-finite
or missing simulated trajectory as a candidate failure. Report subgroups by dataset, density and
flow type, and include a causal constant-velocity sanity comparator.

Both primary errors must drop by at least 5% in point estimate versus **each** of B0/B1/B2, with a
one-sided bound excluding zero gain in each paired contrast. No dataset may show an upper bound
on ADE or FDE regression above 10%. Publish 1 and 2 s errors and per-origin failure counts as
diagnostics. No best-of-N matching or future-conditioned goals. Also publish no-learning ablations
with the same initialization and selected physics backbone and post-fit zero/identity ablations.

### Robot–crowd interaction noninferiority

Use both empirical robot-path replay and closed-loop planner comparisons. Freeze robot body,
robot force settings, collision geometry, observation channels, action rate and planner settings.
The candidate passes only if every bound below satisfies its margin versus each of B0/B1/B2.

- **Human response to observed robot motion.** Use held-out THÖR-MAGNI Scenario 3A/3B trial
  blocks with recorded robot pose and aligned visitor tracks. Preselect origins using observation
  only. At the origin select pedestrians within 3 m whose constant-velocity closest approach to
  the robot within the next 3 s is < 1.5 m. Replay the recorded robot path as an external input to
  every arm without supplying its future to the agent dynamics. Score each 4 s window against
  observed tracks. The upper bound on the increase in absolute error of minimum human–robot
  centre separation is ≤ 0.10 m. For the magnitude of the change in speed from origin to minimum
  over the window and the mean absolute lateral displacement at closest approach relative to
  the origin heading, require increases in absolute error ≤ 0.10 m/s and ≤ 0.10 m respectively.
  Report stationary initial cases separately using the observed route direction for the lateral
  axis when speed < 0.10 m/s. Report signed passing side and disagreement rate for encounters
  where measured lateral separation is ≥ 0.10 m, with a disagreement increase ≤ 5 percentage
  points. Condition on robot drive mode in the aggregation. This test measures pedestrian response
  under recorded robot motion, with no autonomous-planner performance inference.
- **Matched interactive simulation.** Use one frozen ORCA and one frozen predictive MPPI
  configuration from the development base. Run at least 200 matched episodes per planner per
  family in held-out head-on corridor, narrow doorway, crossing and overtaking scenes. Use at
  least two maps per family with equal episode allocation. Freeze the exact config and map digests
  and an independent roster before fitting. Per planner and family, collision rate may increase by
  at most 3 percentage points, success rate may drop by at most 5 percentage points, mean of
  episode minimum signed clearance may drop by at most 0.05 m, and near-contact rate (any
  signed clearance < 0.10 m) may rise by at most 5 percentage points. Use centre distance minus
  robot and pedestrian collision radii for signed clearance, interpolating swept distances between
  ticks. Include timeouts as non-successes. Report stall rate, traversal time and pedestrian
  speed/acceleration quantiles, and inspect paired traces with largest clearance loss. Planner
  success and contact are regression checks. Empirical replay is required for a realism claim.

## Literature and design choices

1. Dirk Helbing and Péter Molnár (1995), *Social force model for pedestrian dynamics*,
   **Physical Review E**. Modelled individual goal drive, interpersonal and boundary interactions
   through forces and simulated collective organisation. Use additive force decomposition and
   an agent-level baseline. [DOI 10.1103/PhysRevE.51.4282](https://doi.org/10.1103/PhysRevE.51.4282)
2. Francesco Farina, Daniele Fontanelli, Andrea Garulli, Antonio Giannitrapani and Domenico
   Prattichizzo (2017), *Walking Ahead: The Headed Social Force Model*, **PLOS ONE**. Transformed
   social-force inputs into body-frame forces and torque with explicit heading dynamics. Use a
   headed comparator and explicitly name the Robot SF variant, which has its own integration
   semantics. [DOI 10.1371/journal.pone.0169734](https://doi.org/10.1371/journal.pone.0169734)
3. Anders Johansson, Dirk Helbing and Pradyumn K. Shukla (2007), *Specification of the Social
   Force Pedestrian Model by Evolutionary Adjustment to Video Tracking Data*, **Advances in
   Complex Systems**. Fit force parameters to video trajectories by evolutionary optimisation.
   Use bounded trajectory-based calibration with the same search budget for each control.
   [DOI 10.1142/S0219525907001355](https://doi.org/10.1142/S0219525907001355) ·
   [Author manuscript](https://arxiv.org/abs/0810.4587)
4. Tobias Kretz, Jochen Lohmiller and Peter Sukennik (2018), *Some Indications on How to
   Calibrate the Social Force Model of Pedestrian Dynamics*, **Transportation Research Record**.
   Related coupled parameters to measurable properties such as queue extent, clearance time,
   maximum density and capacity. Check the fitted parameters against macroscopic measurements
   and report practical identifiability. [DOI 10.1177/0361198118786641](https://doi.org/10.1177/0361198118786641)
5. Jiangbei Yue, Dinesh Manocha and He Wang (2022), *Human Trajectory Prediction via Neural
   Social Physics*, **ECCV**. Embedded a parameterised physical model in a neural differential
   equation and learned its parameters and stochastic dynamics. Borrow learned physical
   parameters and transfer evaluation, with deterministic inference in this study.
   [arXiv:2207.10435](https://arxiv.org/abs/2207.10435) · [ECCV paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136940368.pdf)
6. Sven Kreiss (2021), *Deep Social Force*, **arXiv preprint**. Replaced interaction potential
   shapes with neural approximators in a differentiable simulator and examined head-on locking
   and asymmetric passing. Borrow local-frame pair features plus bounded angular flexibility.
   [arXiv:2109.12081](https://arxiv.org/abs/2109.12081)
7. Alessandro Antonucci, Gastone Pietro Rosati Papini, Paolo Bevilacqua, Luigi Palopoli and
   Daniele Fontanelli (2022), *Efficient Prediction of Human Motion for Real-Time Robotics
   Applications With Physics-Inspired Neural Networks*, **IEEE Access** 10. Embedded SFM dynamics
   in a network for short-term prediction and integrated the model output for fast robot-side
   forecasting. Borrow a CPU budget and explicit handling of the goal assumption.
   [DOI 10.1109/ACCESS.2021.3138614](https://doi.org/10.1109/ACCESS.2021.3138614)
8. Sakif Hossain, Fatema T. Johora, Jörg P. Müller, Sven Hartmann and Andreas Reinhardt (2022),
   *SFMGNet: A Physics-Based Neural Network To Predict Pedestrian Trajectories*, **AAAI-MAKE
   Spring Symposium, CEUR Workshop Proceedings**. Combined an SFM with group forces and an MLP.
   Borrow the explicit physics/neural decomposition and ablate the learned component.
   [arXiv:2202.02791](https://arxiv.org/abs/2202.02791) · [Proceedings paper](https://ceur-ws.org/Vol-3121/paper14.pdf)
9. Armin Seyfried, Bernhard Steffen, Wolfram Klingsch and Maik Boltes (2005), *The Fundamental
   Diagram of Pedestrian Movement Revisited*, **Journal of Statistical Mechanics**. Measured
   single-file speed against spacing and compared the converted relation to planar results.
   Borrow the inversion and its documented domain. [arXiv:physics/0506170](https://arxiv.org/abs/physics/0506170)
10. Julien Cividini, Cécile Appert-Rolland and Hendrik-Jan Hilhorst (2013), *Diagonal patterns
    and chevron effect in intersecting traffic flows*, **EPL**. Analysed stripe and chevron
    formation in a lattice model motivated by orthogonal pedestrian crossings. Borrow the
    directional order hypothesis. [DOI 10.1209/0295-5075/102/20002](https://doi.org/10.1209/0295-5075/102/20002)
11. Pratik Mullick, Sylvain Fontaine, Cécile Appert-Rolland, Anne-Hélène Olivier, William H.
    Warren and Julien Pettré (2022), *Analysis of emergent patterns in crossing flows of
    pedestrians reveals an invariant of ‘stripe’ formation in human data*, **PLOS Computational
    Biology**. Measured striping in controlled human crossings and checked the bisector hypothesis.
    Borrow the edge-cutting detector and stripe orientation convention.
    [DOI 10.1371/journal.pcbi.1010210](https://doi.org/10.1371/journal.pcbi.1010210)

## Candidates and Robot SF interface

### Runtime contract

The existing force factory `fast-pysf/pysocialforce/simulator.py::make_forces` registers desired,
pedestrian social, obstacle and optional group forces. `fast-pysf/pysocialforce/forces.py::SocialForce`
performs the current pair sum, and `DesiredForce` uses `PedState.max_speeds` as its target speed.
In `robot_sf/sim/simulator.py`, `_build_pysf_simulation` creates the PySocialForce config,
`_make_ped_forces` adds per-robot `robot_sf/ped_npc/ped_robot_force.py::PedRobotForce` and optional
adversarial terms, and `Simulator._step_pedestrians` selects native or headed integration. The
headed variants already include pairwise replacement and attenuation. Use these seams and preserve
the force order and post-behaviour timing. Make the same step work through `Simulator` and
`PedSimulator`, including trace-enabled transitions and reset. The learned path is NPC-only and
excludes the controlled ego pedestrian from learned inputs and outputs. The native ego interaction
path still runs.

The proposed experiment config uses `simulation_config.pedestrian_model` in benchmark YAML
(`SimulationSettings.pedestrian_model` in Python, reached via the environment's `sim_config`),
with the following opt-in selectors and a sibling `simulation_config.hybrid_pedestrian` mapping.

| Selector | Required artifact and step semantics |
| --- | --- |
| `calibrated_sfm_v1` / `calibrated_hsfm_v1` | Frozen global fit. At `_build_pysf_simulation`, set `desired_force_config.relaxation_time`, `social_force_config.factor`, `gamma`, `lambda_importance`, and `obstacle_force_config.factor`. Apply free-speed multiplier through the opt-in speed hook. Integrate with native SFM or `hsfm_total_force_v1` respectively. |
| `hybrid_sfm_parameters_v1` | Selected calibrated parent plus bounded per-agent parameter inference. Use configured parent integration. |
| `hybrid_sfm_residual_v1` | B1 parameters plus an additive residual after summing native forces, before native integration. |
| `hybrid_sfm_kernel_v1` | Selected calibrated parent plus an additive delta that replaces only the participating native pair terms algebraically, before parent integration. |

Use a strict versioned manifest carrying `schema_version`, `selector`, `physics_parent`,
`fit_params`, `force_kernel_version`, `obstacle_force_law`, `feature_spec`, `normalization`,
`weights_sha256`, and parent-fit and data-split hashes. The mapping holds `manifest_path` and
`manifest_sha256`. Calibration-only manifests omit the weight payload and retain the same schema
version. Resolve the artifact once, before reset, from a declared artifact root and verify its
SHA-256, schema, sizes, dtypes and finite tensors, with no executable serialization or network
fetch during simulation. Missing or mismatched artifacts and unsupported simulator combinations
raise a configuration error. Reject co-activation with the residual adversary and with additional
headed interaction transforms, including when a configured adversary would otherwise apply later.

First guard on the explicit selector, with no additional work on the legacy path. Omitted config
or `social_force_default` uses the existing code path and legacy serialization. Supplying a hybrid
manifest with a non-hybrid selector is an error. Reuse the enabled research speed hook in fixture
and native stepping. Use `build_pedestrian_model_provenance` in
`robot_sf/benchmark/ped_model_sensitivity.py` for selector and effective-physics metadata. Record
manifest, weights, feature and normalization digests, the fitted parameter values, parent plant,
runtime and fallback status for enabled episodes only. Use `_set_model_variant_stage` for residual
and kernel deltas as consumed by the integrator, with distinct source labels in trace metadata.
Trace on/off gives the same state transitions. Force-off is a research fixture and zeros both the
native and learned pair term while retaining the other forces.

### Learned terms and per-step cost

Let `N` be the number of NPCs, with at most eight directed neighbours per NPC within 3 m for
learned pair operations. Use a deterministic radius search, distance then stable episode row ID
for nearest-eight selection, and stable ID order for summing. The 3 m cutoff applies only to the
learned term. Use a cosine taper `0.5 * (1 + cos(pi * distance / 3 m))` inside the cutoff. The
native all-pairs scan is `O(N²)` and continues to apply to every eligible native pair. Costs below
are additions to the parent step. Each output is a mass-normalised acceleration in m/s² or a
dimensionless factor. Frame axes are current velocity direction at speed ≥ 0.10 m/s and otherwise
current waypoint direction. If both are undefined the learned contribution is neutral.

- **Learned parameters only.** At spawn or replay initialization run a `2 → 16 → 2` tanh MLP
  on speed divided by 1.5 m/s and waypoint distance divided by 10 m, with inputs clipped to
  `[0, 2]`. Inputs are taken before applying learned parameters. Produce two multipliers as
  `1 + 0.25 * tanh(output)`, for per-pedestrian relaxation time and social-force magnitude. Hold
  them until respawn or episode reset. Apply the multipliers to the native desired-force and
  social-force rows respectively while keeping native branching and pair directions. The added
  step cost is `O(N)` with two row scales. Initialization costs 64 multiply-accumulates (MACs)
  per spawn, excluding activation and feature work. Identity coefficients recover the parent.
- **Neural residual force.** For each directed pair feed local relative position, local relative
  velocity, own speed and distance (`6 → 16 → 16 → 2`, tanh hidden layers) into an MLP after
  train-only feature standardisation, clipping to ±5 standard deviations. The residual is the
  sum of tapered local vectors divided by `max(1, count of selected neighbours)`, rotated to
  the world frame and norm-clipped at 0.5 m/s² per agent. A coincident pair uses the defined local
  frame, and the zero-neighbour result is exactly zero. Add only to the pedestrian dynamics.
  The added step cost is deterministic `O(N²)` candidate distance scans with streaming top-eight
  selection and at most 384 MACs per directed neighbour (3072 MACs per NPC), plus frame transforms,
  activation and reduction. Zero output weights and bias recover B1.
- **Learned anisotropy / interaction kernel.** Multiply participating native force pairs by
  `1 + taper(distance) * 0.5 * tanh(w · x)`. Features `x` are a constant, cosine and sine of
  neighbour bearing relative to the local frame, cosine and sine at twice that bearing, and radial
  closing speed divided by 1.5 m/s and clipped to `[-2, 2]`. Use zero delta for coincident centres.
  Compute the native directed pair with the version and shape parameters from
  `_pairwise_social_force_contributions`, using the actual parent scaling. Add the weighted-minus-
  native pair delta only for selected native-eligible pairs. Weight remains in `[0.5, 1.5]`.
  The added step cost is `O(N²)` distance checks, up to 48 MACs per NPC and up to eight extra
  native directed-pair evaluations per NPC. Use the existing pair formula without storing a dense
  `N × N × 2` tensor. Zero coefficients recover the parent.

On the pinned CPU environment, benchmark warm p95 pedestrian-step overhead at `N = 32, 128, 256`
on frozen sparse and dense inputs, at least 100 warm-up plus 1,000 timed steps per case. Require
at most 1 ms added p95 at `N = 128` and 3 ms at `N = 256` for the two pair models, plus at most
25% p95 full simulator-step overhead at `N = 128` on the matched robot fixture. Parameter-only
must add at most 0.2 ms p95 at `N = 128` and 0.5 ms at `N = 256`. Report cold-load cost and memory
separately. The pilot measures these engineering budgets.

Inference uses float64 CPU arrays and fixed-order single-thread calculations with pinned package
versions and CPU target. The execution worker count schedules only complete episodes. Freeze
numeric-library threads, child streams by episode key and artifact bytes, and never rely on task
completion order or process-global random state. Require byte-identical ordered trajectory, force
and score payloads on two repeats at each of 1, 2, 4 and 8 workers in the same pinned environment.
Exclude only documented timing and worker metadata from canonical payloads. Validate native versus
training rollout parity to absolute `1e-8` m and m/s over 40 steps on a parity suite using the same
weights and integrator. Test missing and corrupt artifacts, finite output at zero/one NPC and
coincident centres, rotation equivariance, force cap, group and robot term isolation, and spawn/reset.
Run the repository's base-owned default-path equivalence gate and an omitted-versus-default byte
comparison on simulator and benchmark fixtures, with a legacy serialized config and with tracing.

## Data, licensing and custody

Use the PEDDATA licence table when it is available. The list below is a provisional acquisition
order. The cited CC BY records provide candidates with documented dataset terms. The data lane must
still verify terms for the actual files and version, and review use for training, evaluation,
publication of aggregate results, weights and redistribution separately. Record licence evidence,
version, source and digest for every file class, and fulfil licence conditions before dissemination.
Use trajectories and geometry with permitted access. Publish derivative artifacts only when the
relevant rights permit it. The public repository carries manifests and permitted aggregate outputs.

| Candidate | Intended role and record |
| --- | --- |
| Tordeux et al., *Data from: Prediction of Pedestrian Speed with Artificial Neural Networks* | Closed corridor and bottleneck. Zenodo V1 lists CC BY 4.0. Link the original HERMES recording identities to avoid duplicate trials via Jülich mirrors. [Dataset record](https://zenodo.org/records/1054017) |
| Jülich DATA, *Unidirectional flow, open boundary conditions* and *Bidirectional flow, ordered destination, symmetric flow rate* | Additional corridor sessions and bidirectional validation. Check dataset and file-level licence before use. [Unidirectional release](https://doi.org/10.26165/JUELICH-DATA/SQRJGD) · [Bidirectional release](https://doi.org/10.26165/JUELICH-DATA/MIEMV4) |
| PEDINTERACT / Mullick et al., *Data, metadata and codes used for the research of crossing flows of pedestrians* | Orthogonal and oblique crossing, with acquisition day/cohort isolation. CC BY 4.0 in the DOI metadata. [DataCite record](https://api.datacite.org/dois/10.5281%2Fzenodo.5718431) |
| *Pedestrian movement trajectories and collision avoidance strategies in interweaving pedestrian flow experiment* | Independent interweaving and avoidance sessions if trial grouping and explicit file licence pass. Keep retrospective strategy annotations for stratification only. [Dryad record](https://datadryad.org/dataset/doi:10.5061/dryad.c2fqz619v) |
| THÖR-MAGNI, trajectory subset | Evaluation only, with synchronized robot and people in Scenario 3A/3B. Zenodo lists CC BY 4.0. Verify the software-independent trajectory and map files and robot footprint. [Dataset record](https://zenodo.org/records/10554472) |

Before fitting, normalise source coordinates to metres and time to seconds. Pin map transform,
footprint, origin and timebase. Filter input gaps over 0.2 s, use backward-only estimation at the
origin, and interpolate truth only for scoring between valid labels. Keep fields for dataset and
version, acquisition campaign, day, session, trial, cohort, anonymous track key, scene class and
frame validity. Build connected groups of complete experimental trials sharing a repeated cohort,
participant, recording session, overlapping camera views or duplicate source footage. When IDs do
not establish that sessions are independent, group at the documented campaign or cohort level.
Allocate whole groups approximately 60/20/20 by trial count across train, validation and test,
stratified as far as feasible by flow family. Use stable ordered group keys and a predeclared
split search that first minimizes missing flow families across splits and then minimizes the sum
of absolute deviations from target shares. Break ties lexicographically by ordered split memberships. Exclude one complete additional
site or campaign from fit and selection for a separately reported transfer slice if available.
Publish the exact assignments in the frozen manifest, with each candidate and comparator using
identical splits. Require at least one corridor, one counterflow or interweaving, and one crossing
family in the primary test. Start only with at least eight independent primary test blocks across
at least two campaigns, with at least two blocks per dataset used for a dataset-level gate.
Keep all qualifying THÖR-MAGNI robot blocks outside model fitting, with a minimum of four
independent acquisition blocks and 40 complete scored encounters overall spanning both drive modes.
Use held-out uncertainty bounds as written even with small samples. Preregister precision checks
using development or external estimates. Missing licence, missing grouping metadata, inadequate
coverage or precision means the affected confirmatory gate is blocked or inconclusive.

When a documented instruction fixes the pedestrian route, every arm may use the same known
waypoints. Otherwise choose the walkable exit with smallest angular deviation to the final
observed heading, breaking ties by route distance then stable exit key. Use a straight virtual
waypoint 6 m along observed heading in unmapped open space. At near-zero velocity, use the
observed displacement over the origin history, then nearest walkable exit, then keep the agent
stationary if direction is undefined. Publish an oracle-goal sensitivity only as a separate,
clearly labelled diagnostic. Future endpoints, true future neighbour states, test labels,
identity embeddings, and test-fitted scaling are excluded from training and deployment inputs.
Split before windowing, matching or augmentation. Fit imputation, transforms learned from data,
normalizers and model parameters on train, and use validation for configuration selection. Document all
exclusions and access. Only the data custodian and final evaluator open the held-out labels.
Model lanes receive schema, synthetic fixtures and train/validation partitions.

## Work packages and synchronization

The coordinating lane maintains the issue checklist and frozen artifact index. Each package ships
an immutable head or content hash, pinned environment, executable command, machine-readable scores
or fixtures, and a short decision record with evidence locations. Use owner-separated worktrees and
versioned artifacts. Each reviewer is independent of the package author. Agents advance at the
checks below and record blocked or negative outcomes in the tracker. Author input is unnecessary
for routine research decisions.

| Package and dependencies | Inputs and outputs | Acceptance tests and independent review checklist | Estimate |
| --- | --- | --- | --- |
| A. Data and holdout custody, starts immediately | PEDDATA if available, candidate records and study requirements → verified file/licence manifest, normalized geometry/trajectory schema, split and origin manifests, sealed test labels and coverage report. | Verify checksums and unit transforms against source examples, trial and cohort isolation, disjoint origin membership, timebase and map alignment. Reviewer inspects duplicate recordings, subject reuse, file rights, robot modes and minima, causal features and sample/precision calculations. | 12–20 CPU core-hours, ≤25 GB scratch. |
| B. Pattern and robot measurement, starts on synthetic fixtures in parallel with A | Pinned detector sources, review findings, baseline maps/configs and A's schema → exact replay harness, corrected prospective suite, planner roster/config lock, empirical replay fixtures, metric implementation and versioned scoring code. | Reproduce release fixtures or explain differences with the pinned scripts. Pass periodic translation, interpolated closest approach, signed crossover, exit controls, symmetric lane and rotation/stripe tests and a synthetic robot path with known metrics. Reviewer verifies denominator and threshold semantics, matched controls, precision calculations and planner pairing before test access. | 12–24 CPU core-hours, ≤10 GB scratch. |
| C. Calibrated comparators and opt-in runtime, scaffolds in parallel with A/B, fits after freeze | Plant and A/B contracts → baseline B0/B1/B2 configs/weights, training/validation leaderboard, held-out-neutral base profile choice, verified runtime API and provenance. | Reproduce B0 and force decomposition, run the base-owned default gate, run bounded global fits at equal budget and deliver runtime parity and first determinism/performance profile. Reviewer checks fit scope, optimizer budget, parameter-bound hits and sensitivity, absence of default-path drift and manifest/readback equality. | 40–90 CPU core-hours. |
| D. Candidate training, three parallel lanes after C's handoff | A train/validation, B metrics and C parent artifacts → one frozen checkpoint/config per eligible family, cost and stability receipts and ablations. | Reproduce train/validation metrics from the export, test CPU, input/bounds/zero-effect invariants and worker determinism, and apply validation stop rule. Reviewer inspects fit logs, matched candidate budget, force isolation and ablation results. | 25–70 CPU core-hours each, ≤2 GB artifacts each. |
| E. Independent confirmatory evaluation, after D lock | Frozen candidate and comparator artifacts, B protocol and A test custody → paired ADE/FDE, all pattern/robot endpoint decisions, manifests and descriptive failures. | Verify all hashes before scoring. Run native inference with worker-count equality, score the sealed roster once, regenerate tables from paired records, and spot-check held-out and planner traces. Reviewer checks effect sizes, bounds, missingness, fallback exclusion and every conjunct. | 80–250 CPU core-hours, ≤30 GB retained outputs. |
| F. Synthesis and independent review, after E | E receipt and A–D manifests → decision by arm, negative results, reproducibility record and boundary for any release proposal. | Reviewer unconnected to fitting reruns a frozen subset, verifies tables, effect estimates, ablations and referenced sources against the exact head, and records agreement or fixes. Verify public artifact content and downstream release requirements. | 8–20 CPU core-hours, no training. |

**Protocol freeze.** A and B publish checked licences, split and roster digests, test custody,
geometry/config pin and metrics before any fit. B and C may build and test independently with
synthetic fixtures before this point. Use a validation-only timing and precision pilot to choose
whether to proceed within the declared sample floors and budget. Keep validation, final simulation
rosters and the 0.0.8 replay distinct. Preregister roster derivation and use matching across arms.
Public Git artifacts carry opaque roster IDs and digests. Keep random initialisation values in a
reproduction bundle available to independent reviewers via the approved evidence route.

**Baseline freeze.** Each global fit evaluates 128 deterministic space-filling parameter draws,
including the development default, and at most 64 local bounded refinement evaluations. Minimize
training loss and choose among the best 12 by the validation score, with ties going to the fit
closest to the original configuration in normalized parameter distance. Primary fit loss is
`(ADE_4s + FDE_4s) / 2`, using fixed equal weighting of experimental groups and fitting from a
hashed subset of at most 2,048 training origins. Score finalists on all validation origins. Include
parameter sensitivity from the best 12 and freeze B0/B1/B2 before D selects any model. The same
validation score selects the shared B1/B2 parent for the parameter and kernel models.

**Candidate freeze.** Use the same 4 s joint-rollout loss with a mean-square output penalty
`λ * mean(delta²)`, where delta is the dimensionless departure from identity for parameter or
kernel models, and residual acceleration divided by 0.5 m/s² for the residual. Each family gets
at most 12 validation configurations (`λ ∈ {0, 0.01, 0.1}`, learning rate `∈ {0.0003, 0.001}`, two
initializations), at most 50 epochs each with early stopping after 8 non-improving epochs.
Use float64 Adam with batches of eight full-scene origins and a deterministic batch order. Keep
architecture and scales fixed. Select a single artifact per family by lowest validation loss,
using stronger regularisation then lower measured cost for ties. If a separate differentiable
training backend is needed, require the native parity tests and score every endpoint in Robot SF.
Freeze all admissible configurations, parent revisions, feature tensors, roster and scoring code
before handoff. The final evaluator has read-only access to the frozen artifacts and no model
selection role. At most one confirmatory pass per frozen protocol, with identical retries allowed
for documented infrastructure failures prior to seeing scores.

**Evidence freeze.** Publish versioned, checksummed evaluation records and an independent reviewer
receipt at the exact candidate and evaluator heads. The package estimates sum to 227–614 CPU
core-hours. Budget at most 720 CPU core-hours for the first campaign, with up to 16 concurrent
single-thread workers, at most 4 GiB RAM per worker, 75 GB scratch, and CPU-only operation. Stage
pilot runs on train/validation or synthetic data, then update throughput estimates from those runs
before launching the confirmatory roster. Use pinned recipes and resume per episode key or training
configuration with digest checks, so retries cannot duplicate samples or mix environments.

## Risks and stopping conditions

- **Inadequate data, rights or precision.** Stop the affected gate when licence provenance, map
  geometry, independent split units, causal goals or test coverage cannot be established. Log
  acquisition and compatibility gaps. Synthetic fixtures can complete during the block.
- **No added value.** A learned family must beat both calibrated comparators on validation point
  estimates for both ADE and FDE before opening its test. If the residual fails this screen or
  fails to beat calibrated SFM on either held-out primary error under the specified decision rule,
  end residual work for this campaign and publish the result, including the zero-residual ablation.
  Apply the same decision to the parameter and kernel arms. Stop if none survive. A failed gate
  remains a failed or inconclusive endpoint even if another endpoint improves.
- **Confounding or numerical failure.** Stop candidate promotion for leakage, radius changes,
  unmatched force settings, unstable trajectories, missing mechanism or zero/identity checks,
  worker divergence, default-path difference, silent fallback or an exceeded runtime budget.
  A recoverable engineering fix before holdout lock can use the existing validation roster.
  A substantive post-unseal change requires a new protocol and an unused test partition.
- **Empirical or interactive regression.** Stop the release proposal if any robot noninferiority
  margin fails or is unresolved, even with improved pedestrian ADE/FDE. Describe any supported
  pedestrian-only result at its tested scope. These experiments do not establish crowd safety,
  generalization to arbitrary densities, or realism of human responses to arbitrary robots.
- **Budget or dependency overrun.** Spend only the bounded pilot allocation before a missing
  dependency clears. If a run would exceed the cap, stop and publish completed, valid contrasts and
  outstanding cells. Keep the eligibility rules and test scope frozen.

## Release and dissertation admission

Report the study first as versioned research evidence with exact plant, config, weights, data and
roster hashes and pairwise results. A successful arm can be proposed as an opt-in profile in a new
Robot SF release. A separate release candidate must pin the source commit, model manifest and
weights, locked environment, scenarios, planners, score definitions, tables and artifact checksums.
Reproduce the admitted results from that release and reconcile differences against the development
report before any claim transfer. Milestone 0.2.0 tracks the research, with any release decision
made from the completed evidence. Default-plant selection for the milestone requires separate
evidence on the successor plant.

The dissertation lane requires a new evidence pin in `docs/context/evidence_pins.yaml`, with
release ID, source commit, bundle digest, citable paths and the exact claim boundary. Use the
existing claim ledger and an independent admission review on the exact dissertation head carrying
that pin and proposed wording. The reviewer regenerates or spot-reproduces the decisive tables,
checks data rights and causal splits, compares every registered acceptance test against the receipt,
and records the reviewed SHA and any limitations. Changes to the evidence, code, pin or claim
wording trigger review of the new head. The author's existing admission authority applies only
when a dissertation claim is proposed. Cite 0.0.8 results as the frozen historical release. Any
new numbers appear with a distinct release identifier and explicit provenance.
