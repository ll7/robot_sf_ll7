# Speed limits in the 0.0.8 planner configurations

The published main campaign compared complete configurations, not planners at a common speed.
The source is the [0.0.8 release campaign](release/0.0.8/release_notes.md), at commit
`373dbfde4f39667cf9e8732dabe7df5118bdeab1`. Its differential-drive limit is 2.0 m/s except where
a scenario specifies a lower limit. Planner limits below are the maximum forward commands before
state-dependent slowing; a drive limit can clip them further. The earlier speed-cap swap raised
some limits and lowered others, leaving internal limits unequal. It did not establish the effect
of one common limit.

| Configuration | Release planner ceiling (m/s) | Location and qualification |
| --- | ---: | --- |
| goal | 1.0 | `robot_sf/benchmark/map_runner_policies/goal.py`: default `max_speed` |
| social_force | 1.0 | `configs/algos/social_force_release_v0_0_8.yaml` sets `max_linear_speed` to 2.0, but `social_force_desired_speed` defaults to 1.0 in `robot_sf/planner/socnav_base.py`; the adapter uses their minimum |
| orca | 2.0 | `configs/algos/orca_release_v0_0_8.yaml`: `max_linear_speed` |
| ppo | 2.0 | `configs/baselines/ppo_release_robot_0_0_8_cpu.yaml`: `v_max`; the learned policy and its action semantics remain fixed |
| prediction_planner | 1.6 | `configs/algos/prediction_planner_release_v0_0_8.yaml`: `max_linear_speed` |
| socnav_sampling | 2.0 | `configs/algos/socnav_sampling_release_v0_0_8.yaml`: `max_linear_speed`, bounded by the drive limit |
| sacadrl | 1.0 | `configs/algos/socnav_release_v0_0_8.yaml`: `sacadrl_pref_speed`; discrete speed fractions are multiplied by it and then clipped to `max_linear_speed` |
| scenario_adaptive_hybrid_orca_v2_bottleneck_yield_v4 | 2.0; 1.15 in an ORCA switch | frozen candidate `params.max_linear_speed`, bounded by the drive; `scenario_algo_overrides` has the ORCA cap |
| scenario_adaptive_hybrid_orca_v2_collision_guard_v4 | 2.0; 1.15 in an ORCA switch | frozen candidate `params.max_linear_speed`, bounded by the drive; `scenario_algo_overrides` has the ORCA cap |
| hybrid_rule_v4_fast_progress_static_escape | 2.0 | frozen candidate `params.max_linear_speed`, bounded by the drive |
| hybrid_rule_v4_fast_progress_static_escape_continuous | 2.0 | frozen candidate `params.max_linear_speed`, bounded by the drive |
| guarded_ppo | 2.0; 0.9 for backup risk-DWA | `configs/algos/guarded_ppo_release_v0_0_8.yaml`: `v_max` and `fallback_risk_dwa.max_linear_speed` |
| predictive_mppi | 1.5 | `configs/algos/predictive_mppi_release_v0_0_8.yaml`: `max_linear_speed` |
| risk_dwa | 1.2 | `configs/algos/risk_dwa_release_v0_0_8.yaml`: `max_linear_speed` and absolute `linear_candidates` |

Conditional collision-avoidance, braking, turning, clearance and escape rules may impose lower
speeds; equal global ceilings do not make those rules, policy inputs, or behaviors equivalent.
The treatment must also account for scenario-specific planner overrides and drive limits. A
resolved-configuration audit is required before interpreting any run.
