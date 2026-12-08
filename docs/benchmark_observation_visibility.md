# Benchmark Observation Visibility

Robot SF's map benchmark gives the 0.2.0 release planners a common view of pedestrians. A
pedestrian enters the SocNav observation when their center is within range and visible past
walls and nearer pedestrians. The planner's occupancy grid, a map of occupied cells around the
robot, draws pedestrian and combined layers from the same observation rows. The goal, route
waypoints, robot state and known static map stay available. Episode outcomes and separation
metrics use simulator state. [#10662](https://github.com/ll7/robot_sf_ll7/issues/10662)

## Parameter register

| Setting | Default | Basis |
| --- | --- | --- |
| `enabled` | `true` | Use a shared line-of-sight view to model local perception on a mobile robot. |
| `fov_degrees` | `360.0` | Two scanners facing front and back are a declared operating assumption. Each covers over 180°. Hokuyo UST-10LX specification C-42-04077, p. 3, gives “Scan angle 270°” for one scanner. [Datasheet](https://hokuyo-usa.com/application/files/9916/8011/8552/UST-10LX_Specifications_REV.pdf#page=3) |
| `max_range_m` | `10.0` | Operating assumption for the simulated detection cutoff, using the white-target limit in the same specification, p. 3, “Detection range”. The sheet reports 4 m at 10% diffuse reflectance. Pedestrian tracking range is unsure. [Datasheet](https://hokuyo-usa.com/application/files/9916/8011/8552/UST-10LX_Specifications_REV.pdf#page=3) |
| `static_occlusion` | `true` | A map polygon blocks a detection when the line to the pedestrian's center crosses the polygon interior. |
| `dynamic_occlusion` | `true` | A nearer visible pedestrian blocks the line when it crosses a disk using the scenario's configured pedestrian radius. |
| `tracking_noise_std_m` and `tracking_noise_std_mps` | `0.0` in both channels | The main profile assumes an ideal tracker. The datasheet gives range-measurement accuracy. The noise in tracked pedestrian position and velocity is unspecified. [#10663](https://github.com/ll7/robot_sf_ll7/issues/10663) |
| `memory_for_lost_pedestrians` and `lost_pedestrian_memory_horizon_s` | `true` and `0.5` s | The development measurement below finds that 92.25% of tracks stay within the 0.28 m tolerance through 0.5 s. At 0.6 s the share falls to 86.44%. |

The model assumes perfect association with stable simulator rows for the short history of
pedestrians it has detected. While a measurement is missing, the last measured position advances
at the last measured velocity. The track expires after the registered duration and a fresh
measurement replaces the prediction. The grid uses the same predicted position. A pedestrian
hidden from the start contributes neither a detection nor a predicted track.

The sensitivity profiles add independent Gaussian error per axis to position and velocity after
the visibility test. A 1 s reference interval makes one standard deviation of velocity error
produce the same position error after one second. This sets the relative scales for the
experiment. The position and velocity streams are derived from the episode seed and reserved
observation stream `OBS`. The two streams leave the simulator's draws and each other's draws
unchanged. Positions retain the observation's normal coordinate bounds. The model omits
probabilistic missed detections, false positives and latency. Learned planners run their
existing checkpoints throughout the foundation sprint.

### Derivation of the coasting duration

The development sample uses the [release matrix and its authored budgets](../configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_0_8_candidate_authored.yaml)
at observation-contract commit `0f7098451188ecbfa21583dc6fa9af7bf49d5f59`. The native goal policy
runs each of the 48 scenarios on seeds 1001–1030 at 0.1 s per step regardless of the pedestrians it
sees. The measurement uses 360° visibility, no noise and no coasting. It records simulated
positions, velocities and detection masks from reset through termination in all 1,440 episodes.

Split the history of each pedestrian row at route respawn. Starting at every visible sample
with a subsequent sample on the same track, extrapolate its world position using its velocity
at that start. A track supports a horizon if it has a start with observations through that
horizon and the largest Euclidean position error over all eligible starts and elapsed times
through the horizon is at most 0.28 m, the stipulated body radius. This weights tracks equally.
The empirical 90th percentile must meet the bound, counting tracks with insufficient follow-up
as unsupported at that horizon. At 0.5 s, 4,461 of 4,836 tracks meet the bound. At the next tick,
0.6 s, only 4,180 tracks meet it. Once a track exceeds the bound or has no further samples, it
cannot support a longer horizon under this rule.

Of the 1,358 in-range gaps that ended in redetection, the median duration was 2.2 s and the
90th percentile was 4.9 s. The selected horizon spans 76 gaps (5.6%) and the doubled horizon
spans 241 (17.7%). Another 1,154 gaps ended at a range exit, respawn or episode end and were
excluded from the complete-gap distribution. In the same sample 790 episodes ended in a
collision, which also limits follow-up. The gap distribution shows how often a short,
accurate extrapolation can bridge a measured loss.

Published deletion defaults provide a separate cross-check. With history logic, MATLAB
`trackerGNN` has `DeletionThreshold = [5 5]`, or five missed updates, which is 0.5 s at the
benchmark's update interval. SORT sets `max_age=1` and removes the track when
`time_since_update > max_age`, on the second missed update (0.2 s at this interval). These
are track-deletion rules. The extrapolation error in the benchmark sets the published coasting
duration. [MATLAB trackerGNN](https://www.mathworks.com/help/fusion/ref/trackergnn-system-object.html)
and [SORT source](https://github.com/abewley/sort/blob/2236dff5019565958b84df7d871d41cc1db58ac7/sort.py)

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

The [development selection](../configs/scenarios/sets/foundation_observation_dev_v1.yaml)
uses no noise and the 0.5 s coasting duration. The
[full-visibility control](../configs/scenarios/sets/foundation_observation_full_visibility_v1.yaml)
supplies all pedestrians with zero noise and no coasting. Three noise profiles use
[0.05](../configs/scenarios/sets/foundation_observation_noise_05_v1.yaml),
[0.10](../configs/scenarios/sets/foundation_observation_noise_10_v1.yaml) and
[0.20](../configs/scenarios/sets/foundation_observation_noise_20_v1.yaml) as the per-axis
standard deviation in meters and meters per second. The coasting profiles use
[0 s](../configs/scenarios/sets/foundation_observation_coast_off_v1.yaml), the default 0.5 s,
and [1.0 s](../configs/scenarios/sets/foundation_observation_coast_double_v1.yaml).
Each profile selects the same three scenarios and seeds 1001–1005. The benchmark's separate
noise and tracking-precision interventions stay off. To reproduce a profile in another
scenario, use its `observation_visibility` block in the scenario overrides.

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
