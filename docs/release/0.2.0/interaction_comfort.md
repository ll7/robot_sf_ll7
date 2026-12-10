# Pedestrian comfort metrics in 0.2.0

Author ruling R45 assigns comfort events to the robot's direct effect on pedestrians.
`force_exceed_events` counts one event for each pedestrian and simulation step when the
recorded force from the robot to that pedestrian
exceeds 2.0 m/s² in magnitude. `comfort_exposure` divides that count by the number of episode
timesteps times the number of pedestrian slots.

The original definition used total force, which includes the drive that starts a pedestrian
walking and slows them at their goal. In the main configuration, a pedestrian starting from
rest can receive 2.6 m/s² from that drive alone. An interim definition used the sum of social,
obstacle and robot forces. It could still count events from a crowd or wall even when the robot
exerted no force. The threshold
profile records the force definition so reports can distinguish the results.
[Issue #10721](https://github.com/ll7/robot_sf_ll7/issues/10721) ·
[Metric specification](../../ped_metrics/metrics_spec.md#comfort-metrics)

## Development comparison

The three runs used the same [main campaign configuration](../../../configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml)
with its authored time limits, a 0.1 s timestep and development seeds 1001–1005. In
`francis2023_intersection_wait`, the robot stayed outside the map and exerted zero force on
the pedestrian. Total force counted **30 events per 200 pedestrian-seconds (0.15/s)**.
Interaction force and robot force each counted **0 per 200 pedestrian-seconds**.

The normal runs paired the same 50 scenarios and five seeds for each planner. Each cell below
gives the sum of `force_exceed_events` and the mean of per-episode `comfort_exposure` as a
fraction. The table uses the episodes with values under all three definitions.

| Planner | Paired episodes (of 250) | Total force | Interaction force | Robot force |
| --- | ---: | ---: | ---: | ---: |
| Goal | 235 | 4789 / 0.037459 | 3392 / 0.033818 | 495 / 0.009539 |
| Social Force | 236 | 8412 / 0.038231 | 5537 / 0.034146 | 714 / 0.010044 |
| ORCA | 236 | 7480 / 0.037509 | 5482 / 0.027159 | 291 / 0.001579 |

The total-force definition was undefined in 43 runs. The other definitions recorded zero
events in those runs. All 750 normal runs and five parked controls had matching motion
hashes across the three definitions. The saved seed-1001 motion traces for the parked
control and a Goal run matched byte for byte. The measured revisions were `a2e1e6c05` for
total force, `430f6af29` for interaction force and `d840d6a37` for robot force.

### How often the robot force reaches its cap

The frozen comparison used a 2.5 m/s² cap on the robot force calculated from time to
collision (TTC), the predicted time until the pedestrian and robot touch if they keep moving
as they are. None of those samples reached 2.9 m/s². The former 2.5 m/s² cap was reached in
152 of 723,162 recorded samples under the same tolerance.

The pedestrian clearance change for 0.2.0 raised the cap to 2.9 m/s².
The table reports recorded robot-to-pedestrian force samples within 10⁻⁹ m/s² of that cap in a
separate run on `b2bbbd509`, with 57 scenarios and the same three planners and five seeds. The
recorded force includes the model's reduction for approaches from behind.
[Pedestrian clearance change #10717](https://github.com/ll7/robot_sf_ll7/pull/10717)

| Planner | Pedestrian-steps at cap / recorded | Share | Episodes at cap (of 285) |
| --- | ---: | ---: | ---: |
| Goal | 92 / 181,491 | 0.05069% | 10 |
| Social Force | 280 / 310,773 | 0.09010% | 31 |
| ORCA | 0 / 306,011 | 0.00000% | 0 |

Overall, 372 of 798,275 samples reached the cap. No recorded sample exceeded 2.9 m/s² beyond
the same tolerance. On the 50 scenarios retained from the original matrix, 192 of 763,897
samples reached 2.9 m/s².

## PPO retraining

The [0.2.0 B1002 recipe](../../../configs/training/ppo/expert_ppo_release_contract_b_v0_2_0.yaml)
uses the `route_completion_v3` reward. Its comfort cost takes the fraction of pedestrians whose
robot force exceeds the threshold at each step. The
[impulse recipe](../../../configs/training/ppo/expert_ppo_release_contract_b_v0_2_0_impulse.yaml)
selects `route_completion_v4`. In that variant the comfort cost per step is
`-λ × j_t / J0`. The step impulse `j_t` is the sum of the robot-to-pedestrian force magnitudes
times the step duration. The sum of step impulses is the benchmark's episode impulse for a
complete force recording. The recipe uses a reference impulse `J0` of 9 m/s.
[Campaign force analysis](../../../configs/benchmarks/campaign_v0_2_0_analysis.md#force-from-the-robot-to-pedestrians)

To set the weight `λ`, the Goal controller drove nine episodes on the 0.2.0 world.
The comparison used development seeds 1001–1003 on
`classic_cross_trap_medium`, `classic_head_on_corridor_medium` and
`francis2023_following_human`. Both rewards were evaluated on the same steps.
The mean episode impulse was 0.752 m/s. Matching the mean episode comfort cost of v3
gave `λ = 5.6` after rounding. The mean absolute episode comfort cost was 0.472 for v3
and 0.468 for v4, including episodes with zero force. The respective medians were 0 and
0.090. The comparison sets the scale for training.

The Social Navigation Quality Index version 2 uses its separate robot-attributable force term.

### Replay the PPO comfort calibration

Use the [development replay script](../../../scripts/validation/replay_ppo_comfort_calibration.py)
from the impulse checkout. Run it from the root of each checkout with its locked environment and
the corresponding full Git SHA. For the v3 comparator, use
`f970a542a1343ece93c5d0971512056a563234f7` and pass the script from the impulse checkout.

```sh
# From the impulse checkout, save the script location for both runs.
replay_script="$PWD/scripts/validation/replay_ppo_comfort_calibration.py"
impulse_head=$(git rev-parse HEAD)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 scripts/dev/run_worktree_shared_venv.sh \
  -- python "$replay_script" "$impulse_head" route_completion_v4

# From the v3 comparator checkout, in the same shell.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 scripts/dev/run_worktree_shared_venv.sh \
  -- python "$replay_script" f970a542a1343ece93c5d0971512056a563234f7 route_completion_v3
```

Pair the JSON rows by scenario and seed. Compare step counts, motion digests, episode impulse,
and the v3 cost. Take the mean absolute v3 and v4 costs over all nine rows, including zero-cost
episodes. The Goal controller uses waypoint tracking and the scenario's speed cap, so its actions
are independent of the reward. This replay measures reward scale for that controller.
