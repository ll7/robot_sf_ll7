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
| scenario_adaptive_hybrid_orca_v2_bottleneck_yield_v4 | 2.0; 1.15 in an ORCA switch | [frozen candidate](../configs/policy_search/candidates/scenario_adaptive_hybrid_orca_v2_bottleneck_yield_v4_s30_h600_release_0_0_8_frozen.yaml) `params.max_linear_speed`, bounded by the drive; `scenario_algo_overrides` has the ORCA cap |
| scenario_adaptive_hybrid_orca_v2_collision_guard_v4 | 2.0; 1.15 in an ORCA switch | [frozen candidate](../configs/policy_search/candidates/scenario_adaptive_hybrid_orca_v2_collision_guard_v4_s30_h600_release_0_0_8_frozen.yaml) `params.max_linear_speed`, bounded by the drive; `scenario_algo_overrides` has the ORCA cap |
| hybrid_rule_v4_fast_progress_static_escape | 2.0 | [frozen candidate](../configs/policy_search/candidates/hybrid_rule_v4_fast_progress_static_escape_s30_h600_release_0_0_8_frozen.yaml) `params.max_linear_speed`, bounded by the drive |
| hybrid_rule_v4_fast_progress_static_escape_continuous | 2.0 | [frozen candidate](../configs/policy_search/candidates/hybrid_rule_v4_fast_progress_static_escape_continuous_s30_h600_release_0_0_8_frozen.yaml) `params.max_linear_speed`, bounded by the drive |
| guarded_ppo | 2.0; 0.9 for backup risk-DWA | `configs/algos/guarded_ppo_release_v0_0_8.yaml`: `v_max` and `fallback_risk_dwa.max_linear_speed` |
| predictive_mppi | 1.5 | `configs/algos/predictive_mppi_release_v0_0_8.yaml`: `max_linear_speed` |
| risk_dwa | 1.2 | `configs/algos/risk_dwa_release_v0_0_8.yaml`: `max_linear_speed` and absolute `linear_candidates` |

Conditional collision-avoidance, braking, turning, clearance and escape rules may impose lower
speeds; equal global ceilings do not make those rules, policy inputs, or behaviors equivalent.
The treatment must also account for scenario-specific planner overrides and drive limits. A
resolved-configuration audit is required before interpreting any run.

## Opt-in treatment

For a non-paper campaign with publication export disabled, pass `--common-speed-cap M_PER_S`
and `--common-cap-config-dir DIR` to `scripts/tools/run_camera_ready_benchmark.py`. The command
writes separate campaign, scenario and planner inputs into that persistent directory; it never
edits the source files. Reusing the directory verifies the saved bytes and source identity, and
refuses a mismatch. Use a fresh directory for a changed treatment. The option is absent by
default, so an ordinary campaign uses its original inputs. Unsupported planners, candidate
manifest shapes, kinematics, release SNQI-v2 bindings, and invalid ceilings are refused before
any derived files are written.

The scenario input sets `robot_config.max_linear_speed` for every selected scenario. Each
planner receives `max_linear_speed`; goal also receives `max_speed`, PPO receives `v_max`, social
force receives `social_force_desired_speed`, and SACADRL receives `sacadrl_pref_speed`. Guarded
PPO additionally receives the ceiling in `fallback_risk_dwa.max_linear_speed`. Hybrid candidate
`params`, any overriding family or scenario cap, and each scenario-specific ORCA switch receive
the ceiling after their base configurations are resolved. Adaptive ORCA receives the ceiling in
its candidate parameters and family speed overrides. Risk-DWA's absolute candidate speeds are rescaled
in proportion to its original effective ceiling, including when both settings are inherited from
a candidate manifest's base. Generated candidate manifests drop the release-freeze marker because
the treatment is a new diagnostic configuration.

This treatment changes the learned controllers' operating conditions, including SACADRL's
preferred-speed input and the PPO action clamp. It does not retrain either policy. Conditional
slowing can still give configurations different speeds and is part of the treatment's design,
not proof of identical control policies. Compare the treatment with a matched development-seed
control; do not treat it as a new release or as an isolated effect of speed independent of the
planners' reactions to the new limit.
