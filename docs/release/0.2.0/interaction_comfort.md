# Pedestrian comfort metrics in 0.2.0

The benchmark counts a force exceedance for each pedestrian and simulation step when the
magnitude of their combined social, obstacle and robot forces is above 2.0 m/s². Social
forces include interactions within walking groups. The metrics exclude goal drive, the force
that accelerates a pedestrian toward their walking speed and brakes them at their goal.
`comfort_exposure` is the count divided by the number of pedestrian-timestep slots.

At the main configuration's 1.30 m/s walking speed, the goal drive at rest is 2.60 m/s²
with a 0.50 s response time. The previous definition therefore counted some starts and
stops as discomfort even in a single-pedestrian run. A crowd or a wall can still cause an
event when there is no robot. See [issue #10721](https://github.com/ll7/robot_sf_ll7/issues/10721)
and the [metric specification](../../ped_metrics/metrics_spec.md#comfort-metrics).

## Development comparison

Both runs used the [main campaign configuration](../../../configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml)
with its authored horizons, a 0.1 s timestep and development seeds 1001–1005. In
`francis2023_intersection_wait`, the robot stayed outside the map and exerted no force on
the pedestrian. The rate fell from **30 events per 200 pedestrian-seconds (0.15/s)** to
**0 per 200 pedestrian-seconds**. The pedestrian's simulated motion matched byte for byte.

The normal runs paired all 50 scenarios with each planner and seed, for 750 episode pairs.
The table sums `force_exceed_events` and averages per-episode `comfort_exposure` over the
pairs with both values. Exposure is shown as a fraction.

| Planner | Pairs with values | Force events, before → after | Mean exposure, before → after |
| --- | ---: | ---: | ---: |
| Goal | 235 | 4789 → 3392 | 0.037459 → 0.033818 |
| Social Force | 236 | 8412 → 5537 | 0.038231 → 0.034146 |
| ORCA | 236 | 7480 → 5482 | 0.037509 → 0.027159 |

The old benchmark omitted both values in 43 of the normal runs. The new benchmark
recorded zero events in those runs. All 750 normal pairs had matching motion trace hashes.
The saved motion trace for Goal driving through `francis2023_intersection_wait` at seed 1001
also matched byte for byte. The baseline was `a2e1e6c05` and the metric change ran at
`273fe9242`. This comparison checks the definition on development runs.

The 0.2.0 threshold profile records the force definition. Keep older results with their
original definition when comparing reports. The Social Navigation Quality Index version 2
continues to use its separately recorded robot-attributable force term.

## PPO retraining

The [0.2.0 B1002 recipe](../../../configs/training/ppo/expert_ppo_release_contract_b_v0_2_0.yaml)
uses the `route_completion_v3` reward. Its comfort cost now reads the fraction of pedestrians
with an interaction-force exceedance at each step. An ordinary start or stop no longer incurs
this cost by itself. A strong interaction can incur a cost where the goal drive previously
cancelled part of the force. This lane tested the reward input without training a policy.
