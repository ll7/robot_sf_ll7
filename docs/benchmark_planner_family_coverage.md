# Benchmark Planner-Family Coverage Matrix

This document maps the current `robot_sf_ll7` planner/config stack to Alyassi-style planner
families for benchmark-facing use. It is intended to prevent manuscript-side repos from overclaiming
support that is only partial, experimental, or still roadmap-only.

For machine-checkable campaign planning, use
`configs/benchmarks/planner_readiness_matrix_v1.yaml`. The YAML matrix records the same conservative
readiness boundary with explicit `execution_mode`, `readiness_status`, `availability_status`,
`row_status`, and `counts_as_success_evidence` fields.

Use this matrix conservatively:

* Treat `implemented and benchmarkable` rows as the only rows safe to cite as currently runnable
  benchmark support.
* Treat `implemented but experimental` rows as available for controlled benchmark experiments, but
  not baseline-ready by default.
* Treat `conceptually adjacent only` rows as partial proxies, external anchors, or preparatory
  infrastructure, not as evidence that the corresponding literature family is fully covered.
* Treat `missing` rows as roadmap items only.

The matrix is benchmark-facing. It reflects current entrypoints, config surfaces, readiness guards, 
and kinematics/adapters in this repository, not a generic literature survey.

## How To Use This Matrix

* Current in-repo runnable support appears only in the `Current In-Repo Support` section below.
* External-family anchor rows are useful for manuscript interpretation and benchmark-roadmap
  context, but they must not be cited as implemented in-repo benchmark support.
* Conceptual adjacency is not a support claim. If a row depends on a source-harness reproduction, 
  wrapper spike, or design overlap rather than a current repo entrypoint, keep the claim boundary
  conservative.

## Current In-Repo Support

| Alyassi-style family | Coverage status | Planner / config entrypoint | Planner-facing input / observation contract | Kinematics / adapter status | Benchmark note |
| --- | --- | --- | --- | --- | --- |
| Goal-following heuristic baseline | implemented and benchmarkable | `algo=goal` ; no planner-specific config path | Structured state: robot pose/velocity/goal/radius, agent pose/velocity/radius, obstacle segments | Native unicycle command output; differential-drive compatible in the frozen paper profile | Baseline-ready; canonical paper baseline |
| Force-based interaction baseline | implemented and benchmarkable | `algo=social_force` ; adapter metadata emitted by benchmark runner | Same structured state fields as `goal` ; force-based interaction adapter | Adapter emits unicycle commands; differential-drive compatible in the frozen paper profile | Baseline-ready; canonical paper baseline |
| Reciprocal-avoidance interaction baseline | implemented and benchmarkable | `algo=orca` ; adapter metadata emitted by benchmark runner | Same structured state fields as `goal` ; reciprocal-avoidance adapter | Adapter emits unicycle commands; differential-drive compatible in the frozen paper profile | Baseline-ready; canonical paper baseline, dependency-sensitive to `rvo2` availability |
| Hybrid reciprocal-avoidance local planning | implemented but experimental | `algo=hrvo` ; canonical config `configs/algos/hrvo_camera_ready.yaml` | Structured state: robot pose/velocity/goal/radius plus nearby pedestrian pose/velocity/radius; local HRVO cone construction runs in world-velocity space | Adapter emits unicycle commands; differential-drive compatible in current benchmark stack | Testing-only local implementation informed by upstream HRVO references; static obstacles still rely on final heading-safe projection and this row is not headline-ready |
| End-to-end learned navigation baseline | implemented and benchmarkable | `algo=ppo` ; canonical benchmark configs under `configs/training/ppo/` and benchmark algo config under `configs/baselines/ppo_15m_grid_socnav.yaml` | Dict observation keyed to the trained model input contract, for example `occupancy_grid` , `goal_current` , `robot_position` , and optional predictive foresight fields | Native mixed command path with adapter support; benchmark output contract normalizes to unicycle semantics; differential-drive compatible in the frozen paper profile | Benchmarkable when provenance and quality-gate requirements are met; still tracked conservatively in generic readiness metadata |
| Safety-aware learned navigation | implemented but experimental | `algo=guarded_ppo` ; canonical benchmark config under `configs/algos/guarded_ppo_camera_ready.yaml` | PPO dict observation contract plus short-horizon safety veto metadata | Mixed native/adapter path; differential-drive compatible in current benchmark stack | Internal experimental safety-aware representative only; not a justified SoNIC-family equivalence claim |
| Prediction-aware local planning | implemented but experimental | `algo=prediction_planner` ; canonical config `configs/algos/prediction_planner_camera_ready.yaml` | Structured state plus predictive-planning parameters such as horizon, clearance, TTC, rollout lattice, and predictive checkpoint id | Adapter emits unicycle commands; differential-drive compatible in the frozen paper profile | Implemented and benchmark-runnable, but still experimental and checkpoint-dependent |
| Prediction-aware sequence optimization | implemented but experimental | `algo=predictive_cem` ; config `configs/algos/predictive_mppi_camera_ready.yaml` | Structured state plus learned prediction rollout terms and short sequence-optimization controls | Adapter emits unicycle commands; differential-drive compatible in principle | Explicit testing-only planner; blocked unless `allow_testing_algorithms: true` |
| Non-learning dynamic-window / sampling local planning | implemented but experimental | `algo=dwa` with [`configs/algos/dwa_classic.yaml`](../configs/algos/dwa_classic.yaml), plus `algo=risk_dwa` , `algo=hybrid_rule_local_planner` , `algo=mppi_social` , `algo=hybrid_portfolio` , `algo=stream_gap` , `algo=gap_prediction` | Structured state plus planner-specific acceleration-window, local risk, TTC, lattice, or veto parameters | DWA emits unicycle commands and is differential-drive-only; other adapters vary | Implemented for controlled R&D, but guarded as testing-only because benchmark value is still unstable |
| Corridor-commitment / TEB-inspired local planning | implemented but experimental | `algo=teb` ; canonical config `configs/algos/teb_commitment_camera_ready.yaml` | Structured state plus short-horizon occupancy-grid probes and persistent side-commit state | Native unicycle command output; differential-drive compatible in current benchmark stack | Testing-only native concept planner; sanity-bench runnable, not benchmark-promoted |
| Off-policy deep RL learned navigation (SAC) | implemented but experimental | Training entrypoint `scripts/training/train_sac_sb3.py` ; training config under `configs/training/sac/` ; benchmark algo config under `configs/baselines/` once quality-gate passed | Same observation contract as PPO: `drive_state + rays` or `socnav_struct` ; same normalised continuous action space | Native continuous action output; differential-drive compatible via the same adapter path as PPO | Gate training (50 k steps) required before checkpoint promotion; do not cite as benchmarkable until a checkpoint passes the quality gate and a `configs/baselines/sac_*.yaml` entry is added |
| Human-state-aware / crowd-aware deep RL proxies | implemented but experimental | `algo=sacadrl` , `algo=socnav_sampling` ; no paper-facing frozen config | Structured state through legacy adapter/model-specific contracts | Adapter emits unicycle commands; differential-drive compatibility depends on adapter path | Present as adapter/model-sensitive legacy baselines, but not part of the frozen paper-facing matrix |
| SocNavBench adapter family | conceptually adjacent only | `algo=socnav_bench` ; dependency-sensitive adapter path; focused re-entry probe `configs/benchmarks/socnav_bench_reentry_probe.yaml` | External benchmark-style observation/adapter contract | Adapter emits unicycle commands when dependencies are present | Present as a bridge/proxy, not as fully integrated benchmark-facing family support; re-entry requires fail-fast dependency-backed proof, non-zero focused-probe success, and bounded runtime before broader paper-compatible evaluation |
| World-model RL challenger family | conceptually adjacent only | DreamerV3 BR-08 configs under `configs/training/rllib_dreamerv3/` | RLlib observation contract ( `drive_state + rays` and benchmark-aligned `socnav_struct + occupancy_grid` challenger profiles) | Uses RLlib env-runner stack rather than the PPO rollout stack; no frozen paper-facing planner row yet | Training and parity support exist, but benchmark evidence is still pending; do not claim benchmarked family support yet |

## External Family Anchors / Prototype References

| Alyassi-style family | Coverage status | Planner / config entrypoint | Planner-facing input / observation contract | Kinematics / adapter status | Benchmark note |
| --- | --- | --- | --- | --- | --- |
| CrowdNav family | conceptually adjacent only | `docs/context/issue_601_crowdnav_feasibility_note.md` | CrowdNav-family joint robot/human state packing with source-simulator normalization and temporal context | Adapter-heavy; source policy semantics are simulator-native rather than Robot SF `unicycle_vw` | External anchor only; historical family anchor, not current in-repo benchmark support |
| `social-jym` JAX social-navigation stack | conceptually adjacent only | `docs/context/issue_729_social_jym_assessment.md` ; `docs/context/issue_792_social_jym_source_harness.md` ; `docs/context/issue_905_social_jym_wrapper_spike.md` ; `docs/context/issue_907_social_jym_sarl_parity.md` ; `docs/context/issue_909_social_jym_policy_provenance.md` | JAX source-harness state/info/action/reset-key contract with SocialNav/LaserNav observations, ORCA/SFM/HSFM human models, and CADRL/SARL/SARL-PPO-style policy surfaces | Adapter-heavy; overlapping holonomic/unicycle action semantics; one-human SARL input parity is proven, but holonomic-to-unicycle projection loses lateral/reverse semantics and reproducible trained SARL/SARL-PPO policy artifacts are absent from the pinned checkout | Source-harness reproduction, one-step random-action SARL Robot SF wrapper smoke, and controlled one-human input parity work in isolated/ephemeral dependency environments; upstream source references missing local SARL/SARL-PPO artifacts, so Robot SF benchmark smoke remains unjustified and must fail closed until durable trained-policy provenance is found |
| CrowdNav_HEIGHT | implemented but experimental | `algo=crowdnav_height` ; `docs/context/issue_742_awesome_robot_social_navigation_mining.md` , `docs/context/issue_629_planner_zoo_research_prompt.md` | CrowdNav-lineage heterogeneous interaction graph transformer with upstream graph/state construction and source-harness checkpoint expectations | Adapter-heavy and runtime-legacy; now runs through a model-only Robot SF wrapper that reconstructs the upstream dict observation and projects discrete delta-v/delta-theta actions into `unicycle_vw` | Experimental wrapper only; keep source-harness fidelity, observation reconstruction, and checkpoint provenance caveats explicit |
| DSRNN-style graph-attention family | conceptually adjacent only | `docs/context/issue_600_dsrnn_stretch_follow_up.md` | CrowdNav-descended graph and temporal state packing with recurrent neighborhood encoding layered on top of source simulator observations | Adapter-heavy and history-sensitive; source policy semantics remain simulator-native and require source-harness proof before any `unicycle_vw` wrapper claim | Stretch roadmap anchor only; keep behind the first attention and prediction-family spikes |
| SoNIC safety-aware family | conceptually adjacent only | `docs/context/issue_601_crowdnav_feasibility_note.md` , `docs/context/issue_602_guarded_ppo_profile.md` | SoNIC-family model-specific observation stack with bundled predictor/policy checkpoints; not the same as internal PPO dict observations | Adapter-heavy; source semantics remain model/simulator-specific, while internal `guarded_ppo` stays native `unicycle_vw` with a reactive guard | Prototype only; do not treat internal `guarded_ppo` as SoNIC-family support |
| Go-MPC | conceptually adjacent only | `docs/context/issue_599_go_mpc_assessment.md` | Kinodynamic MPC stack requiring robot state `(x, y, theta, v, w)` plus ordered obstacle states and RL guidance inputs | Solver-locked and adapter-heavy; differential-drive / kinodynamic family shape, but tied to FORCESPro runtime | Reference only; not current repo support and not pursued now |
| ACMPC-inspired learned-MPC local planner | conceptually adjacent only | `docs/context/issue_3985_acmpc_feasibility_assessment.md` | Proposed Robot SF-native actor-critic reinforcement learning policy with a differentiable model predictive control layer; would need declared `observation_t`, robot/goal/pedestrian/map inputs, differentiable dynamics, and checkpoint provenance | High adapter burden; upstream ACMPC is quadrotor-racing code, so Robot SF support would require a native ground-robot dynamics model and optional differentiable-MPC dependency proof before any planner row | Assessment-only concept source; conditional go for a design/source-harness child, no current adapter, config, benchmark evidence, or paper-facing claim |
| SAGE MPC-transfer graph RL | conceptually adjacent only | `docs/context/issue_1369_sage_mpc_transfer_assessment.md` | Source-side DGL graph over robot, humans, circular obstacles, and walls after RVO-derived robot-frame feature construction; depends on source `CrowdSim-v0` semantics and offline MPC replay-buffer provenance | Differential source action surface with two-dimensional `ActionDiff` values; requires explicit scaling/projection proof before any Robot SF `unicycle_vw` claim | Monitor only; MIT source exists, but no dependency pins, checkpoints, source buffer, or inference-only command were found, and the README says the training part is not fully organized |
| DR-MPC | conceptually adjacent only | `docs/context/issue_771_drmpscnav_assessment.md` | Residual MPC + RL stack requiring robot pose/velocity/goal, human trajectory stacks, RVO2/pysteam-based crowd sim interface | Python + torch + RVO2 + pysteam, no explicit license file (assessment needed) | Reference only; assessment anchor with a fail-closed wrapper path, not current benchmark support |
| SICNav | conceptually adjacent only | `docs/context/issue_771_drmpscnav_assessment.md` | Bilevel MPC with ORCA-based human prediction; robot pose/velocity/goal + crowd state + path points | Python + CasADi/IPOPT/Acados + RVO2; MIT license, checkpoint-ready | Reference only; testing-only wrapper exists, but it remains behind `allow_testing_algorithms: true` |
| Navground | conceptually adjacent only | `docs/context/issue_2442_navground_assessment.md` | Upstream local-navigation behavior API with `Pose2`, current velocity, `Target`, local environment state, and built-in ORCA, HRVO, Human-like (`HL`), and Social Force behaviors | PyPI `navground==0.7.0` imports locally and emits finite `Twist2` commands through `2WDiff` in a source-harness smoke; no Robot SF adapter, registry row, or benchmark runner path exists | Prototype-only external framework assessment; HL is the least redundant candidate, while ORCA/SocialForce overlap existing baselines and HRVO is best treated as a parity comparator. See also `docs/context/issue_2550_navground_adapter_spike.md` for the full API mapping, failure modes, and verdict. |
| NeuPAN | conceptually adjacent only | `docs/context/issue_1368_neupan_point_obstacle_assessment.md` | Source-side point-cloud obstacle contract: robot state `(x, y, theta)` plus obstacle points `(2, N)` and optional point velocities | `diff` is closest to `unicycle_vw`; `acker` and `omni` need separate projection/holonomic handling; GPL-3.0 source must remain external unless explicitly approved | Monitor/source-side only; interesting as a non-social reactive point-obstacle comparator, not social-navigation or benchmark-ready support |
| `safe_control` safety-controller family | conceptually adjacent only | `docs/context/issue_695_safe_control_feasibility_note.md` | Waypoint-tracking controller loop requiring model-specific robot state, waypoint lists, and explicit obstacle arrays | Closest path is unicycle-compatible in principle, but adapter-heavy and blocked by missing optional runtime dependencies in the current repo environment | Reference only; not current repo support and not pursued now |
| Tentabot-style motion-primitive value policies | conceptually adjacent only | `docs/context/policy_search/2026-05-20_tentabot_motion_primitive_assessment.md` | Learned scoring over motion primitives using per-candidate occupancy/value features; source implementation is ROS/Gazebo/OpenAI-ROS-based and license-unclear | Closest Robot SF path is a native reimplementation as a learned scorer over existing `unicycle_vw` candidate lattices; no upstream source-code reuse or adapter claim | Promising design reference for a future Robot SF-native scorer spike, not current benchmark support |
| Pred2Nav | conceptually adjacent only | `docs/context/issue_604_pred2nav_assessment.md` | Legacy crowd-simulation state with trajectory-history-aware predictive rollout scoring and predictor-pluggable controller terms | Holonomic / `ActionXY` controller boundary with explicit projection burden to Robot SF `unicycle_vw` | Reference only; license-blocked and not current repo support |
| gym-collision-avoidance / CADRL family | conceptually adjacent only | `docs/context/issue_605_gym_collision_avoidance_reference_note.md` | Source-specific per-agent structured state dict with exact state ordering, normalization, and nearby-agent clipping | Unicycle-like but adapter-heavy; source policy uses `[speed, delta_heading]` rather than Robot SF `unicycle_vw` | Prototype only; canonical external CADRL-family reference, not current benchmark support |
| IGAT (Intention Aware Robot Crowd Navigation with Attention-Based Interaction Graph) | conceptually adjacent only | `docs/context/issue_770_igat_st2_attention_assessment.md` | CrowdNav-lineage structured robot/human state plus Gumbel Social Transformer intent prediction over the pedestrian set; adds pedestrian trajectory history requirement beyond HEIGHT | Adapter-heavy; likely delta-v/delta-theta action output, requiring explicit `unicycle_vw` projection plus additional trajectory-history adapter surface | Prototype only; MIT license, checkpoints available, `test.py` exists; identical legacy Python 3.6–3.8 stack to HEIGHT; no benchmark advantage over existing `crowdnav_height` wrapper without an explicit intent-prediction ablation study |

## Missing Families

| Alyassi-style family | Coverage status | Planner / config entrypoint | Planner-facing input / observation contract | Kinematics / adapter status | Benchmark note |
| --- | --- | --- | --- | --- | --- |
| Diffusion / transformer / multimodal social trajectory planners | missing | none | none | none | No current in-repo benchmark-facing implementation |
| Full MCTS / long-horizon belief-space predictive planning | missing | none | none | none | Not currently implemented; only partial short-horizon predictive planning exists |

## Reverse Driving In The 0.2.0 Release Planners

From 0.2.0 the differential-drive robot may drive backwards, capped at the forward speed cap of
1.67 m/s ([#10675](https://github.com/ll7/robot_sf_ll7/issues/10675)). The experimental scenario profile
`configs/scenarios/classic_interactions_francis2023_foundation_reverse_v1.yaml` turns it on; the
frozen 0.0.8 release input stays forward-only. One switch decides: the plant's
`limited_reverse` with `max_reverse_speed`. Every map-runner command projection reads the plant's
signed speed floor, so a planner's own configuration can neither add nor remove reverse
(`allow_backwards: true` remains a deprecated alias for reverse at the forward cap).

A planner can reverse only if it asks for a negative speed. Hybrid v4 keeps forward-only candidates
in the 0.2.0 main profile even after the code default plant enables reverse. The maintainer's
development-seed rule requires a variant to hold every success, collision, and timeout outcome row
and improve at least one. Hybrid v4 reverse missed that rule in the
[paired development check](context/issue_10675_reverse_hybrid_v4_paired.md). The experiment enables
`v4_reverse_candidates_enabled` in planner params alongside the experimental scenario profile.

The table classifies the 14 release planners. "Method cannot" means the published method has no
backward motion. A planner that cannot reverse may simply be weaker, and that is part of the
comparison. "Adapter-limited" means the method can produce backward motion but our adapter
removes it; lane DRIVEBK2 fixes those adapters.

| Planner | Reverses | Why |
| --- | --- | --- |
| `goal` | method cannot | Pure goal pursuit: turn toward the goal and drive forward |
| `sacadrl` | method cannot | The published GA3C-CADRL action set has only forward speeds; the upstream checkpoint is used as trained |
| `hybrid_rule_v4_fast_progress_static_escape` | available, not selected (dev-seed rule) | Experimental signed dynamic-window and static-escape candidates use rear-checked rollouts and plant-derived direction dwell |
| `hybrid_rule_v4_fast_progress_static_escape_continuous` | available, not selected (dev-seed rule) | As above |
| `scenario_adaptive_hybrid_orca_v2_bottleneck_yield_v4` | available, not selected (dev-seed rule) | The Hybrid v4 selection applies in its hybrid scenarios. Its ORCA scenarios follow the `orca` row |
| `scenario_adaptive_hybrid_orca_v2_collision_guard_v4` | available, not selected (dev-seed rule) | The Hybrid v4 selection applies in its hybrid scenarios. Its ORCA scenarios follow the `orca` row |
| `orca` | available, not selected | The 0.2.0 profile sets `orca_velocity_conversion: forward_only`. Reverse gave equal outcomes in the [paired development check](experiments/10675-orca/results.md), and the rule there keeps forward-only. Without that setting the adapter reverses only as an escape when the way ahead is blocked ([limited reverse design](design/limited_reverse.md)) |
| `social_force` | adapter-limited (fixed in lane DRIVEBK2) | The force can point backwards; the adapter projects it onto forward motion |
| `risk_dwa` | adapter-limited (fixed in lane DRIVEBK2) | The dynamic window starts at zero speed |
| `predictive_cem` | adapter-limited (fixed in lane DRIVEBK2) | Samples are clipped to nonnegative speed |
| `prediction_planner` | adapter-limited (fixed in lane DRIVEBK2) | Reverse candidates exist behind a switch that the release configuration leaves off |
| `socnav_sampling` | adapter-limited (fixed in lane DRIVEBK2) | The heading fan only points forward and speeds are clipped at zero |
| `ppo` | adapter-limited (fixed in lane DRIVEBK2) | The adapter clips the policy's speed at zero; the checkpoint is evaluated as trained |
| `guarded_ppo` | adapter-limited (fixed in lane DRIVEBK2) | As `ppo`; its fallback planner is `risk_dwa` |

### Backward driving on and off

The ten planners of the 0.2.0 comparison are in different states, and not for one reason. The hybrids
and ORCA were held to a development rule, the other five were not. The table lists what the published method does,
the state in the comparison and the one setting that gives the other state. Nothing else changes with it.

| Planner | Published method | 0.2.0 state | Other state |
| --- | --- | --- | --- |
| `goal` | No external method, turns and drives forward | off | none |
| `sacadrl` | Forward speeds only, checkpoint used as trained | off | none |
| `social_force` | A force changes a velocity that may point in any direction, a front is not defined ([Helbing and Molnár 1995](https://arxiv.org/abs/cond-mat/9805244)) | on | robot: `limited_reverse: false` |
| `orca` | The robot "can move in any direction", a front is not defined ([van den Berg et al. 2011](https://gamma.cs.unc.edu/ORCA/publications/ORCA.pdf)) | off | planner: `orca_velocity_conversion: reverse_capable` |
| `socnav_sampling` | Forward only: speed between 0 and the maximum ([Bansal et al. 2019](https://arxiv.org/abs/1903.02531), section 3), the vehicle model behind the reference sampler | on, added here | robot: `limited_reverse: false` |
| `risk_dwa` | Forward only: the speeds shown run from 0 to 90 cm/s ([Fox et al. 1996](https://www.cs.cmu.edu/~motionplanning/papers/sbp_papers/integrated1/fox_dynam_window_collision.pdf), Fig. 5) | on, added here | robot: `limited_reverse: false` |
| `prediction_planner` | Own scoring. The related method lets the robot move in any of 16 directions ([Chen et al. 2020](https://arxiv.org/abs/1909.13165)) | on | robot: `limited_reverse: false` |
| `predictive_cem` | The optimizer takes the limits it is given ([Pinneri et al. 2020](https://arxiv.org/abs/2008.06389)) | on, added here | robot: `limited_reverse: false` |
| Both hybrids | No external method | off | planner: `v4_reverse_candidates_enabled: true` |

`limited_reverse: false` belongs under `scenario_overrides.robot_config` of a campaign. Every run records the
robot's reverse cap (`robot_reverse_speed_cap_m_s`), the switch and the planner's configuration.
`tests/planner/test_backward_driving_states.py` drives all ten planners in both states.

Episodes on a differential or bicycle drive record the signed plant speed per step
(`robot.forward_speed_m_s` in the simulation step trace) and report `reverse_time_s`,
`reverse_distance_m` and `direction_changes`. `curvature_mean` and
`socnavbench_path_irregularity` read a backward step in the direction the body faces, so
changing between forward and reverse along one line is not counted as a turn.

## Notes On Interpretation

* `baseline-ready` in the benchmark stack currently means `goal`, `social_force`, and `orca`.
* `ppo` is benchmarkable and paper-facing when provenance and quality-gate requirements are
  satisfied, but it is still tracked conservatively in the generic readiness catalog because the
  benchmark stack distinguishes generic availability from paper-grade promotion.
* Testing-only planners (`risk_dwa`, `hybrid_rule_local_planner`, `mppi_social`,
  `predictive_cem`, `hybrid_portfolio`, `stream_gap`, `gap_prediction`) are intentionally guarded
  by `allow_testing_algorithms: true` to prevent accidental inclusion in broad or paper-facing runs.
* `DSRNN-style graph-attention family` is currently a sequencing note, not an implementation plan:
  keep it behind the first attention-family and prediction-family source-harness spikes.
* For the current consolidated CrowdNav-family learned-policy decision, see
  `docs/context/policy_search/issue_1367_crowdnav_family_verdict.md`. That note keeps
  `crowdnav_height` as the existing experimental representative and recommends no new first
  integration from CrowdNav / SARL, RGL, DS-RNN, CrowdNav++ / IGAT, HEIGHT, or GenSafeNav / SoNIC
  until the relevant graph/history, checklist, and source-reproduction gates for each candidate
  land.
* Manuscript-facing repos should cite this matrix alongside concrete benchmark artifacts and should
  not infer that a partially related planner family is fully covered unless it appears above as
`implemented and benchmarkable` .
