# 0.0.8 overtaking planner speed review

The 0.0.8 replay recovered 14 speed declarations above the 0.7 m/s drive
limit in `francis2023_pedestrian_overtaking`. The drive enforces that limit
when applying commands. Planner-local caps can still affect which commands
or rollouts are selected before the drive applies them. The dispositions
below describe those code paths and possible effects. [Scenario override][matrix]
· [Differential-drive clip][drive] · [#10560][issue]

## Evidence

The archived main bundle at [version DOI 10.5281/zenodo.23150472][archive]
contains 420 overtaking episode records across 14 arms. Its checksum manifest
verified and has SHA-256
`15b5e5267a80f1716492282b95463811809c745a6da3d1a0a254ca79b688be42`.
The manifest binds the [campaign YAML][campaign] at source
`373dbfde4f39667cf9e8732dabe7df5118bdeab1` with SHA-256
`de627db9f2999b17ed56378b9d793ee13a4b1bc15d1eb442513360d45f6d76d5`.
For each arm, the replay joined the scenario's archived planner metadata with
its bound source declarations. That source supplies the nested guarded PPO
fallback config, which the archived config projection omits. `goal` has no
speed copy in this report. Each row below is keyed by arm and field in the
same scenario.

All 120 v4 observations (30 per arm) record `drive_limits.max_linear_speed`
and `effective_max_linear_speed` of 0.7 m/s with a configured 2.0 m/s ceiling.
The v4 rollout code takes the minimum when selecting speeds and checking
braking. Sampling has its own bound speed cap. The historic record supports
these code-path explanations. The possible effects in the other rows are
qualitative. [v4 binding][v4-bind] · [v4 cap][v4] · [Sampling cap][sampling]

## Dispositions

The comparison reference is 0.7 m/s in every row.

| Arm | Field | Planner value (m/s) | Disposition and possible effect |
| --- | --- | ---: | --- |
| `guarded_ppo` | `fallback_risk_dwa.max_linear_speed` | 0.9 | Real difference. The guard builds its Risk DWA child from this block. Its speed lattice can include candidates above the drive cap. The archive records 10 `fallback_safe` decisions, without attributing any decision to this setting. [Guard binding][guard] · [Risk DWA][dwa] |
| `guarded_ppo` | `v_max` | 2.0 | Real difference. The PPO command can reach the guard with a higher requested speed. Guard rollout and selection can depend on that request. [Guard policy][guard-policy] · [PPO command][ppo] |
| `hybrid_rule_v4_fast_progress_static_escape` | `max_linear_speed` | 2.0 | Clipped to 0.7 in the v4 planner. [v4 cap][v4] |
| `hybrid_rule_v4_fast_progress_static_escape_continuous` | `max_linear_speed` | 2.0 | Clipped to 0.7 in the v4 planner. [v4 cap][v4] |
| `orca` | `max_linear_speed` | 2.0 | Real difference. The ORCA solver uses this ceiling for its velocity constraint radius. A wider feasible set can change the selected avoidance velocity. [ORCA solver][orca] |
| `ppo` | `v_max` | 2.0 | Real difference. The PPO adapter caps a unicycle request with this value. Requests in the range from 0.7 to 2.0 can saturate at the drive, reducing the distinctions between policy outputs. [PPO command][ppo] |
| `prediction_planner` | `max_linear_speed` | 1.6 | Real difference. It scales the predictive speed lattice and risk cap. The planner can score trajectories the drive cannot track at the requested speed. [Predictive lattice][prediction] |
| `predictive_mppi` | `max_linear_speed` | 1.5 | Real difference. The risk-scaled sampling cap uses this setting, so nominal candidates can assume faster progress than the drive allows. [MPPI speed cap][mppi] |
| `risk_dwa` | `max_linear_speed` | 1.2 | Real difference. It bounds the density-scaled cap and the dynamic window. Candidate velocities and their scored clearances can differ from a lattice capped at 0.7. [Risk DWA][dwa] |
| `sacadrl` | `max_linear_speed` | 2.0 | Real difference. The adapter limits the selected model action by this cap before the drive. Higher selected speeds can saturate when applied. [SACADRL action][sacadrl] |
| `scenario_adaptive_hybrid_orca_v2_bottleneck_yield_v4` | `max_linear_speed` | 2.0 | Clipped to 0.7 in the v4 branch selected for this scenario. [v4 cap][v4] |
| `scenario_adaptive_hybrid_orca_v2_collision_guard_v4` | `max_linear_speed` | 2.0 | Clipped to 0.7 in the v4 branch selected for this scenario. [v4 cap][v4] |
| `social_force` | `max_linear_speed` | 2.0 | Explained by an intermediate 1.0 m/s cap. `resolution_independent_v2` takes the smaller of this declaration and the desired speed. A request can still exceed the 0.7 drive limit. [Social-force cap][social] · [Desired-speed default][social-default] |
| `socnav_sampling` | `max_linear_speed` | 2.0 | Clipped to 0.7 by `bounded_v2`. The archived sampling diagnostics record the bound drive limit, and the planner uses it in `v_cap` even with the optional braking envelope disabled. [Sampling binding][sampling-bind] · [Sampling cap][sampling] |

[issue]: https://github.com/ll7/robot_sf_ll7/issues/10560
[archive]: https://doi.org/10.5281/zenodo.23150472
[campaign]: https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_0_8_candidate_authored.yaml#L84
[matrix]: https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml#L92-L111
[drive]: https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/robot_sf/robot/differential_drive.py#L191
[guard]: https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/robot_sf/planner/guarded_ppo.py#L1393-L1396
[guard-policy]: https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/robot_sf/benchmark/map_runner/map_runner.py#L1653-L1680
[ppo]: https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/robot_sf/baselines/ppo.py#L916-L930
[v4-bind]: https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/robot_sf/planner/hybrid_rule_local_planner.py#L554-L562
[v4]: https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/robot_sf/planner/hybrid_rule_local_planner.py#L810-L815
[orca]: https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/robot_sf/planner/socnav_orca.py#L949-L974
[prediction]: https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/robot_sf/planner/socnav_prediction.py#L910-L936
[mppi]: https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/robot_sf/planner/predictive_mppi.py#L246-L253
[dwa]: https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/robot_sf/planner/risk_dwa.py#L570-L593
[sacadrl]: https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/robot_sf/planner/socnav_sacadrl.py#L159-L177
[social]: https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/robot_sf/planner/socnav_social_force.py#L461-L474
[social-default]: https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/robot_sf/planner/socnav_base.py#L349
[sampling-bind]: https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/robot_sf/planner/socnav_base.py#L1333-L1357
[sampling]: https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/robot_sf/planner/socnav_sampling_v2.py#L547-L550
