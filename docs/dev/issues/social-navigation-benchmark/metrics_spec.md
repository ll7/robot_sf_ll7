# Metric Definitions (Draft)

Let episode index $i$, timestep $t \in \{0,\dots,T-1\}$, robot state $r_t$, pedestrians $P_t = \{ p_t^k \}$.
Use Euclidean norm $\|\cdot\|$.

## Metric definition versions

`robot-sf-metrics.v2` corrects issue #10007 F4/F5/F7/F8 and D-055 path curvature. Unmarked historical
rows and anchors, including published 0.0.7, mean `robot-sf-metrics.v1`.
The episode JSON envelope remains `v1`; its `metric_schema_version` identifies meaning.
These versions cannot be pooled or scored with each other's SNQI normalization assets.
Unmarked inputs carrying exclusive v2 fields are refused; legacy scalar-only rows remain v1.
Simulation and paired native traces now use v2. Readers accept v1/v2 independently and refuse
mixed-reference pairs or cohorts; source schema identity survives trace adapters.
See [the migration and probe evidence](../../../context/issue_10007_fxm_metrics.md).

- Freeze the reset pose, route waypoints, completion policy, goal zone and final sampled goal.
  Goal-zone-entry completion uses the continuous polygonal shortest path from reset to the
  goal-zone set, cached per scenario/seed and geometry. This robot-centre reference avoids
  obstacle interiors without adding footprint inflation or grid rounding. Waypoint-radius
  completion retains the Theta* point reference. Efficiency and SNQI-v2 ideal time share it.
- `path_efficiency` is shortest reference / travelled path through completion, only on
  successful episodes. Failures return NaN (JSON null); finite-value aggregation therefore
  averages successful runs. Values are never clipped: `path_efficiency_reference_violation`
  flags success values above one. The continuous zone reference is no longer than any
  successful collision-free trajectory by construction.
- With post-step samples, `reached_goal_step` is a zero-based **completed action index**.
  Elapsed successful goal time is `(index + 1) * dt`, and normalized time is `(index + 1) / H`.
  The synthetic runner retains reset as sample 0 and explicitly sets
  `robot_pos_includes_reset=True`; its completion sample index already counts completed steps.
- Path geometry includes reset-to-first-post-step travel. Safety, pedestrian, and force
  arrays remain post-step aligned; reset adds no collision/force exposure sample.
- Deadlock v2: for each **15-sample** window (14 intervals), first minus last remaining
  route arclength must be **<= 0.05 m**. Project positions onto the closest segment of the
  waypoint polyline frozen at reset, including its reset-to-first-waypoint leg. Earliest
  segment breaks ties; retreat remains visible rather than using cumulative-max progress.
  Count overlapping windows only when their
  last sample precedes the episode's terminal sample. Deadlock requires at least one
  such window and **neither success nor collision**. Diagnostics retain stall windows
  even on successful/collision episodes; `max_no_progress_run` counts consecutive
  stalled window starts. Synthetic callers without waypoints use the straight reset/first
  position-to-goal route.
- `jerk_mean` divides acceleration differences by `dt`, preserving the existing first
  `T-2` differences and denominator. Fewer than three acceleration samples give zero;
  invalid `dt` gives an unavailable (`NaN`) value.

## Core Metrics
1. $\text{success} = 1$ if goal reached before horizon $H$ without collision; else $0$.
2. $\text{time\_to\_goal\_norm} = \frac{\text{steps\_to\_goal}}{H}$ if success else $1.0$.
3. $\text{collisions} = \left| \{ t : \min_k d(r_t, p_t^k) < d_{\text{coll}} \} \right|$.
4. $\text{near\_misses} = \left| \{ t : d_{\text{coll}} \le \min_k d(r_t, p_t^k) < d_{\text{near}} \} \right|$.
5. $\text{min\_distance} = \min_t \min_k d(r_t, p_t^k)$.
6. $\text{path\_efficiency} = \frac{L_{\text{shortest}}}{L_{\text{actual}}}$ (successful episodes only; NaN on failure; unclipped).

### Convenience / Diagnostics
- $\text{avg\_speed} = \frac{1}{T} \sum_{t=0}^{T-1} \| v_t \|$ (average robot speed magnitude).
	Useful for sanity checks and distribution plots; not part of SNQI.

### Cooperative Completion-Time Diagnostic
- $\text{aggregated\_time} = \max_{a \in A}((s_a+1) \cdot dt)$ for the explicitly requested
  cooperative agent set $A$, where `s_a` is the first goal-reaching step in
  `EpisodeData.cooperative_goal_steps`.
- `cooperative_agents=None` preserves the existing single-robot `time_to_goal` behavior.
- Empty requests, missing mappings or agents, negative/non-integral steps, invalid timestep
  values, and negative indices return `NaN`; goal completion is never inferred from positions.
- All-agent aggregation is explicit: callers pass every known agent index. The optional mapping
  is not currently populated by episode producers, so this contract is implementation/test
  evidence only and does not establish a benchmark result.

## Force / Comfort Metrics
7. $\text{force\_quantiles}(q50,q90,q95)$: quantiles of all pedestrian force magnitudes $\|F_t^k\|$.
8. $\text{per\_ped\_force\_quantiles}(q50,q90,q95)$: per-pedestrian force quantiles. For each pedestrian $k$, compute $M_k = \{\|F_{t}^k\|_2 : t = 0,\dots,T-1\}$; then compute quantiles $Q_k(q) = \text{quantile}(M_k, q)$ for each $q \in \{0.50, 0.90, 0.95\}$. Episode value is the mean across pedestrians: $\frac{1}{K} \sum_{k=1}^K Q_k(q)$. Returns NaN when $K=0$; single-pedestrian case ($K=1$) returns individual quantiles; NaN force samples are excluded using `nanquantile` and `nanmean`.
9. $\text{force\_exceed\_events} = \left| \{ (t,k): \|I_t^k\| > \tau_{\text{force}} \} \right|$.
   In 0.2.0, $I_t^k$ is the sum of social, obstacle and robot forces acting on pedestrian $k$ at
   step $t$. The sum excludes goal drive. The force quantiles above use the total force $F_t^k$.
10. $\text{comfort\_exposure} = \frac{\text{force\_exceed\_events}}{K\,T}$, where $K$ is the number
    of pedestrian slots in the aligned episode samples.

## Smoothness / Energy
11. $\text{jerk\_mean} = \frac{1}{T-2} \sum_{t=0}^{T-3} \| (a_{t+1} - a_t)/dt \|$ (m/s^3) where $a_t$ is robot acceleration.
12. Metric v2 `curvature_mean` is the arc-length mean absolute path curvature (rad/m):
    $\sum_{j=0}^{M-2}|\operatorname{wrap}_{[-\pi,\pi]}(\phi_{j+1}-\phi_j)| /
    \max(\sum_{j=0}^{M-1} ds_j, 1.0\,\mathrm{m})$.
    For consecutive recorded path positions (including reset when available),
    $ds_i=\|p_{i+1}-p_i\|$ and $\phi_i=\operatorname{atan2}(p_{i+1}-p_i)$.
    Retain **only steps with $ds_i\ge 10^{-3}$ m**, then turn between consecutive
    retained directions: discarded steps add neither turning nor length. Rotating in
    place followed by departure counts the path turn once. When the episode records
    the signed plant speed, a step driven backwards uses $\phi_i+\pi$ (the direction
    the body faces), so changing between forward and reverse along one line adds no
    turn (issue #10675); without that record a reversal counts $\pi$.
    The denominator floor is **1.0 m**, and fewer than two retained steps return
    **0.0**. Nonfinite displacements are ignored; the result is finite and nonnegative.
    Named implementation constants: `CURVATURE_MIN_DISPLACEMENT_M` and
    `CURVATURE_LENGTH_FLOOR_M`. Timestep does not enter this geometric definition.

    Reverse driving (issue #10675), from the signed plant forward speed $v_t$
    recorded per post-step sample; a step counts as backwards when
    $v_t < -10^{-6}$ m/s (`REVERSE_SPEED_EPS_M_S`): `reverse_time_s` is $dt$ times
    the number of backward steps, `reverse_distance_m` the summed displacement of
    backward steps, and `direction_changes` the number of sign changes of $v_t$ with
    standstill samples skipped. All three are NaN when no signed speed is recorded.

    Historical metric v1 retains the original time mean $|v\times a|/|v|^3$
    from position differences. Speeds **<=1e-9 m/s contribute zero samples** to
    that mean (they are not removed from its denominator); nonfinite curvature
    samples are filtered. Fewer than four positions or invalid `dt` return zero.
    Pass the historical row's resolved `metric_schema_version` explicitly to
    `curvature_mean` for v1 recomputation. New computations default to v2.

    D-055 replaces the near-zero-speed singularity, which otherwise lets creeping
    dominate smoothness. SNQI-v2 K still divides by its frozen matching-definition
    p95 anchor and clips to [0,1]; recalibration is separate. Pre-D-055 v2 rehearsal
    scalars are superseded diagnostic values, never current-v2 calibration inputs.
13. $\text{energy} = \sum_{t=0}^{T-1} \| a_t \|$.

## Optional Field Metrics
14. $\text{force\_gradient\_norm\_mean} = \frac{1}{M} \sum_{m=1}^M \| \nabla F(x_m,y_m) \|$ along sampled path points $(x_m,y_m)$.

## Composite Index (SNQI) (Draft)
\[
	ext{SNQI} = w_1\,\text{success} - w_2\,\text{time\_to\_goal\_norm} - w_3\,\text{norm\_collisions} - w_4\,\text{norm\_near\_misses} - w_5\,\text{comfort\_exposure} - w_6\,\text{norm\_force\_exceed} - w_7\,\text{norm\_jerk}
\]

Normalization: $\text{norm}_x = \frac{x - b_{\text{med}}}{b_{p95} - b_{\text{med}} + \varepsilon}$ using baseline distribution (random or simple planner); clamp to $[0,1]$.

## Default Constants (Initial)
- $d_{\text{coll}} = 0.25\,\text{m}$
- $d_{\text{near}} = 0.5\,\text{m}$
- $\tau_{\text{force}} = 2.0\,\text{m}/\text{s}^2$ for the interaction-force count
- $\varepsilon = 10^{-6}$

## Open Choices
- Weight selection procedure (grid search maximizing rank stability across scenario subsets)
- Whether to include path_efficiency directly or encode via time_to_goal_norm

## Coverage Status (as of 2025-10-24)
- Implemented & documented: success, time_to_goal_norm, collisions, near_misses, min_distance, mean_distance, path_efficiency, force_quantiles (q50/q90/q95), per_ped_force_quantiles (q50/q90/q95), force_exceed_events, comfort_exposure, jerk_mean, curvature_mean, energy, force_gradient_norm_mean, avg_speed (diagnostic).
- SocNavBench subset (vendored): socnavbench_path_length, socnavbench_path_length_ratio, socnavbench_path_irregularity. Note: this is a subset of upstream metrics, not the full SocNavBench suite.
- Documented but partially specified/optional: mean interpersonal distance (pending), force field divergence (pending).

### Missing data handling (runtime semantics)
- K=0 pedestrians → collisions/near_misses=0; distance metrics return NaN when undefined.
- Total-force summaries may return NaN when force arrays are missing, all zeros, or non-finite.
- With pedestrians present, the two comfort metrics require finite interaction-force samples.
  A recorded interaction force of zero is a valid sample.
- force_gradient_norm_mean returns NaN unless `force_field_grid` (X,Y,Fx,Fy) is provided.
- time_to_goal returns NaN if the goal is not reached; timeout is recorded separately.

## Validation & Tests
- Empty crowd: collisions=0, near_misses=0, comfort_exposure=0
- An isolated start from rest with no interaction above the threshold counts zero events.
- A robot force above the threshold counts even when goal drive reduces the total force magnitude.
- Curvature: straight line → 0; circle of radius R → ≈ 1/R; invalid $\Delta t$ (0/NaN) → 0

## Next
Finalize constants & add symbol table; implement metric module + unit tests.
