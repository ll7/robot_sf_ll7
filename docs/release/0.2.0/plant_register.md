# Robot plant values for 0.2.0

The robot plant is the simulated body and drive that all planners command.
The reference campaign follows the collision radius and drive limits in
`robot_sf/common/robot_defaults.py`. The release planners that used their
own 1.0 m radius now read the footprint from the environment.

| Setting | 0.2.0 | Frozen 0.0.8 | Source |
| --- | ---: | ---: | --- |
| Robot collision radius | 0.35 m | 1.0 m | Half the 697 mm length of a Starship-class delivery robot (697 × 569 mm), [Science Museum Group collection record](https://collection.sciencemuseumgroup.org.uk/objects/co8697500/starship-technologies-self-driving-delivery-robot); maintainer ruling 2026-12-11, replacing the 0.45 m circumscribed circle. The radius sensitivity arms use 0.30, 0.40 and 0.45 m. |
| Maximum turn rate | 1.0 rad/s | 1.0 rad/s | Clearpath Husky A200 navigation setting `TrajectoryPlannerROS.max_vel_theta`. SocNavBench limits the turn rate to ±1.1 rad/s. [Husky configuration, line 16](https://github.com/husky/husky/blob/41e15d283a8d955938204e79554a875264417bb9/husky_navigation/config/planner.yaml#L16), [SocNavBench configuration, line 207](https://github.com/CMU-TBD/SocNavBench/blob/2724ea85ff22ca61a88ee95285dfc3fa056656c6/params/user_params.ini#L207). |
| Maximum angular acceleration | 3.2 rad/s² | 1.0 rad/s² | Husky A200 navigation setting `TrajectoryPlannerROS.acc_lim_theta`. [Husky configuration, line 11](https://github.com/husky/husky/blob/41e15d283a8d955938204e79554a875264417bb9/husky_navigation/config/planner.yaml#L11). |
| Maximum linear acceleration | 1.0 m/s² | 1.0 m/s² | Declared comfort assumption for starting near pedestrians. The source review found no applicable measured limit. |
| Maximum braking deceleration | 2.5 m/s² | Equal to linear acceleration | Husky A200 navigation setting `TrajectoryPlannerROS.acc_lim_x`. The ROS planner uses the same bound on both sides of the velocity window. [Husky configuration, line 10](https://github.com/husky/husky/blob/41e15d283a8d955938204e79554a875264417bb9/husky_navigation/config/planner.yaml#L10), [ROS velocity window, lines 550–557](https://github.com/ros-planning/navigation/blob/f44bb1fc2810399165115cc98b530fe4b9397c18/base_local_planner/src/trajectory_planner.cpp#L550-L557). |

The Husky settings come from its navigation software. The frozen 0.0.8 roster
selects its historical settings explicitly. For 0.2.0 use the [main campaign](../../../configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml)
and its [release matrix](../../../configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml).
The default forward limit is 1.67 m/s. The reverse limit is 0.50 m/s for
planners that may drive backward and zero for the others.
An authored speed cap takes precedence over the forward default. The
reference pedestrian radius is 0.28 m. The 0.58 m doorway is narrower
than the robot diameter and wider than the reference pedestrian diameter.
