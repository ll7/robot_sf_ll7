# Benchmark Observation Visibility

Robot SF's map benchmark gives the 0.2.0 release planners a common view of pedestrians. A
pedestrian enters the SocNav observation when their center is within range, within the forward
field of view, and visible past walls and nearer pedestrians. The planner's occupancy grid,
a map of occupied cells around the robot, draws pedestrian and combined layers from those same
detections. The static layers use the known map. Episode outcomes and separation metrics use
simulator state. [#10662](https://github.com/ll7/robot_sf_ll7/issues/10662)

| Setting | Default | Basis |
| --- | --- | --- |
| `enabled` | `true` | Operating assumption. Use a shared line-of-sight view to model local perception on a mobile robot. |
| `fov_degrees` | `270.0` | Hokuyo UST-10LX specification C-42-04077, p. 3, “Scan angle”. Centering the sweep on the robot's forward axis is an operating assumption. [Datasheet](https://hokuyo-usa.com/application/files/9916/8011/8552/UST-10LX_Specifications_REV.pdf#page=3) |
| `max_range_m` | `10.0` | Operating assumption for the simulated detection cutoff, using the white-target limit in the same specification, p. 3, “Detection range”. The sheet reports 4 m at 10% diffuse reflectance. Pedestrian tracking range is unsure. [Datasheet](https://hokuyo-usa.com/application/files/9916/8011/8552/UST-10LX_Specifications_REV.pdf#page=3) |
| `static_occlusion` | `true` | Operating assumption. A map polygon blocks a detection when the line to the pedestrian's center crosses the polygon interior. |
| `dynamic_occlusion` | `true` | Operating assumption. A nearer visible pedestrian blocks the line when it crosses a disk using the scenario's configured pedestrian radius. |
| `tracking_noise_std_m` | `0.0` | The datasheet gives range-measurement accuracy, and the standard deviation of tracked pedestrian centers is unsure. Use 0.05 m per axis in the sensitivity arm as a declared perturbation to test the effect of small position errors. [#10663](https://github.com/ll7/robot_sf_ll7/issues/10663) |

The sensitivity arm adds independent Gaussian position error per axis to detections after the
visibility test and leaves their velocity values intact. It uses a separate random stream derived
from the episode seed. Positions retain the observation's normal coordinate bounds. This geometric
model leaves probabilistic missed detections, false positives, latency and appearance outside its
scope. Learned planners run their existing checkpoints during the foundation sprint. They may see
a changed input distribution and will be retrained after the foundation.

## Release planner inputs

The [published 14-arm configuration](../configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_0_8_candidate_authored.yaml)
is the roster for this audit. Goal reads the robot and goal. The other arms use the benchmark
SocNav producer. Both PPO checkpoints resolve to its dictionary observation, with tracked
pedestrians and an occupancy grid. They use the checkpoint registry's `grid_socnav_v1` entries
at [model/registry.yaml:264](../model/registry.yaml#L264) and
[model/registry.yaml:1100](../model/registry.yaml#L1100). Raw LiDAR rays belong to the separate
sensor-fusion mode and are absent from this roster.

| Release arm | Pedestrian input and source | Other sources |
| --- | --- | --- |
| `prediction_planner` | SocNav rows build the forecast input [socnav_prediction.py:485](../robot_sf/planner/socnav_prediction.py#L485) | Known static map [socnav_prediction.py:290](../robot_sf/planner/socnav_prediction.py#L290) |
| `goal` | Ignores pedestrian input [map_runner.py:965](../robot_sf/benchmark/map_runner/map_runner.py#L965) | Robot pose and goal |
| `social_force` | SocNav rows produce pedestrian forces [socnav_social_force.py:513](../robot_sf/planner/socnav_social_force.py#L513) | Static obstacles [socnav_social_force.py:1030](../robot_sf/planner/socnav_social_force.py#L1030) |
| `orca` | SocNav rows supply neighbors [socnav_orca.py:395](../robot_sf/planner/socnav_orca.py#L395) | Known walls or obstacle layer [socnav_orca.py:653](../robot_sf/planner/socnav_orca.py#L653) |
| `ppo` | SocNav dictionary passed to PPO [map_runner.py:1353](../robot_sf/benchmark/map_runner/map_runner.py#L1353) | Checkpoint selects dictionary keys, including grid [ppo.py:548](../robot_sf/baselines/ppo.py#L548) |
| `socnav_sampling` | SocNav rows enter rollout scoring [socnav_base.py:907](../robot_sf/planner/socnav_base.py#L907) | Known static geometry or obstacle layer [socnav_base.py:1334](../robot_sf/planner/socnav_base.py#L1334) |
| `sacadrl` | SocNav rows become learned policy agent states [socnav_sacadrl.py:331](../robot_sf/planner/socnav_sacadrl.py#L331) | Robot and goal |
| `scenario_adaptive_hybrid_orca_v2_bottleneck_yield_v4` | Hybrid SocNav input [hybrid_rule_local_planner.py:640](../robot_sf/planner/hybrid_rule_local_planner.py#L640) | Static geometry [hybrid_rule_local_planner.py:572](../robot_sf/planner/hybrid_rule_local_planner.py#L572) |
| `scenario_adaptive_hybrid_orca_v2_collision_guard_v4` | Hybrid SocNav input [hybrid_rule_local_planner.py:640](../robot_sf/planner/hybrid_rule_local_planner.py#L640) | Static geometry [hybrid_rule_local_planner.py:572](../robot_sf/planner/hybrid_rule_local_planner.py#L572) |
| `hybrid_rule_v4_fast_progress_static_escape` | Hybrid SocNav input [hybrid_rule_local_planner.py:640](../robot_sf/planner/hybrid_rule_local_planner.py#L640) | Static geometry [hybrid_rule_local_planner.py:572](../robot_sf/planner/hybrid_rule_local_planner.py#L572) |
| `hybrid_rule_v4_fast_progress_static_escape_continuous` | Hybrid SocNav input [hybrid_rule_local_planner.py:640](../robot_sf/planner/hybrid_rule_local_planner.py#L640) | Static geometry [hybrid_rule_local_planner.py:572](../robot_sf/planner/hybrid_rule_local_planner.py#L572) |
| `guarded_ppo` | PPO dictionary plus SocNav rows in the action guard [map_runner.py:1655](../robot_sf/benchmark/map_runner/map_runner.py#L1655), [guarded_ppo.py:349](../robot_sf/planner/guarded_ppo.py#L349) | Checkpoint grid and static wall context |
| `predictive_mppi` | SocNav rows build the forecast input [predictive_mppi.py:227](../robot_sf/planner/predictive_mppi.py#L227) | Static geometry [predictive_mppi.py:129](../robot_sf/planner/predictive_mppi.py#L129) |
| `risk_dwa` | SocNav rows drive rollout and pedestrian clearance checks [risk_dwa.py:176](../robot_sf/planner/risk_dwa.py#L176) | Static geometry [risk_dwa.py:148](../robot_sf/planner/risk_dwa.py#L148) |

The unfiltered pedestrian grid was the bypass on the audited paths that use it. The optional
runtime safety filters are separate benchmark interventions. The release configurations leave
them off, and their ground-truth inputs serve intervention experiments. Planning cutoffs still
govern decisions within each arm. For example, ORCA's 10 m neighbor search limits the solver's
work on supplied tracks. The 10 m observation cutoff applies before the solver. A full-visibility
run restores the wider input, and ORCA's own search radius still applies.
[socnav_base.py:316](../robot_sf/planner/socnav_base.py#L316),
[socnav_orca.py:432](../robot_sf/planner/socnav_orca.py#L432)

## Control and sensitivity profiles

Use the [development selection](../configs/scenarios/sets/foundation_observation_dev_v1.yaml)
with the default settings, the
[full-visibility, zero-noise control](../configs/scenarios/sets/foundation_observation_full_visibility_v1.yaml)
for the previous observation path, or the
[0.05 m sensitivity profile](../configs/scenarios/sets/foundation_observation_noise_v1.yaml)
to change only centroid noise. Each selects the same three scenarios and development seeds.
To apply the same profiles elsewhere, copy the corresponding `observation_visibility` block
to the scenario or scenario overrides. Omitted values inherit the shared defaults. The separate
benchmark-level noise and tracking-precision interventions are off for all three profiles.

The episode row's `algorithm_metadata.observation_digest` records SHA-256, the number of policy
calls, and the effective geometric contract. The hash covers the ordered observations at the entry
to the benchmark policy after any benchmark-level perturbations. It includes the data available
for PPO's key selection and for prediction or guard processing. Replay should use the same schema,
episode inputs and runtime. The visibility values are also in the scenario identity, which prevents
resume from treating archived full-visibility rows as current rows. The
`tracked_agents_no_noise` observation-level label is retained for checkpoint input compatibility.
Use the digest's `visibility` block to check the conditions of a specific episode.

SocNav identity experiments may add `ordering_tie_break: stable` or `include_track_ids: true`
with `tracking_config`. These track IDs come from observation associations and are for diagnostic
experiments.

## CLEAR Tracking Diagnostics

Issue [#3505](https://github.com/ll7/robot_sf_ll7/issues/3505) adds a diagnostic
bridge for CLEAR Multi-Object Tracking Accuracy (MOTA) and Multi-Object Tracking
Precision (MOTP). The helper compares an oracle `ScenarioBelief` with a
visibility-limited or otherwise degraded `ScenarioBelief` using pedestrian
entity IDs as the correspondence contract.

The metrics remain opt-in and diagnostic. They expose `clear_mota`,
`clear_motp_m`, missed-detection counts, false-positive counts, and ID-switch
counts only when episode metadata carries `clear_tracking_uncertainty.enabled:
true`. Zero-noise oracle-vs-oracle comparison reports perfect MOTA and zero MOTP
offset. These columns do not claim calibrated camera/LiDAR performance or
real-sensor validity.
