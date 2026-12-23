# Pedestrian comfort metrics in 0.2.0

Comfort events measure the robot’s direct effect on pedestrians.
`force_exceed_events` counts one event for each pedestrian and simulation step when the
recorded force from the robot to that pedestrian
exceeds 2.0 m/s² in magnitude. `comfort_exposure` divides that count by the number of episode
timesteps times the number of pedestrian slots. An empty crowd yields zero.
Missing force samples for the whole episode with people present yield NaN.

The original definition used total force, which includes the drive that starts a pedestrian
walking and slows them at their goal. In the main configuration, a pedestrian starting from
rest can receive 2.6 m/s² from that drive alone. An interim definition used the sum of social,
obstacle and robot forces. It could still count events from a crowd or wall even when the robot
exerted no force. The threshold
profile records the force definition so reports can distinguish the results.
[Issue #10721](https://github.com/ll7/robot_sf_ll7/issues/10721) ·
[Metric specification](../../ped_metrics/metrics_spec.md#comfort-metrics)

## PPO retraining

The [first 0.2.0 recipe](../../../configs/training/ppo/expert_ppo_release_contract_b_v0_2_0.yaml)
uses the `route_completion_v3` reward. Its comfort cost takes the fraction of pedestrians whose
robot force exceeds the threshold at each step. The
[impulse recipe](../../../configs/training/ppo/expert_ppo_release_contract_b_v0_2_0_impulse.yaml)
selects `route_completion_v4`. In that variant the comfort cost per step is
`-λ × j_t / J0`. The step impulse `j_t` is the sum of the robot-to-pedestrian force magnitudes
times the step duration. The sum of step impulses is the benchmark's episode impulse for a
complete force recording. The recipe uses a reference impulse `J0` of 9 m/s.
[Campaign force analysis](../../../configs/benchmarks/campaign_v0_2_0_analysis.md#force-from-the-robot-to-pedestrians)

The default weight is 5.6 in [the reward implementation](../../../robot_sf/gym_env/reward.py).
These rewards train a policy. They do not rank planners. The Social Navigation
Quality Index version 2 has its own term for the force caused by the robot.
