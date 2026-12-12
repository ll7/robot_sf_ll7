# Pedestrian clearance around the robot

The 0.2.0 pedestrian model predicts a time to collision with the robot
from their positions and velocities. A pedestrian can slow down or step
aside before the bodies touch. In the first 0.2.0 model, a pedestrian
walking straight at a stopped robot could keep moving into it because
the 2.5 m/s² avoidance cap was below the 2.6 m/s² acceleration toward
the pedestrian's goal from rest. A path tangent to the two bodies could
also become an overlap during a simulation step.

The model now caps the avoidance acceleration at 2.9 m/s² and adds
0.06 m to the sum of the two radii when predicting a collision. A
30 s head-on sweep with 33 starting states at the 0.1 s simulation step
kept body clearance with this pair of values. At 2.9 m/s² and a 0.04 m
margin, 22 of those starts still led to overlap. The 0.06 m margin also
kept clearance in a test that starts on a tangent and turns slightly
toward the robot. The collision check still uses the two body radii.

In the doorway probe, a pedestrian could still overlap a stopped robot
while following the wall. The contact solver limits a pedestrian's
inward speed before reaching the robot, leaving room to brake even
when other pedestrians push from behind. The projection can remove
up to 2.5 m/s² times the step duration from the pedestrian's previous
inward speed. The cap uses the mean deceleration measured during
abrupt pedestrian stops by Parisi, Negri and Bruno. If there is too
little distance to brake, such as after a late robot stop, the
benchmark still records body contact after the robot applies its
next command. [Parisi, Negri and Bruno (2016), Table II](https://link.aps.org/pdf/10.1103/PhysRevE.94.022318#page=7)

Karamouzas, Skinner and Guy predict contact by extrapolating the paths
of two discs in the supplement to their 2014 paper (Eq. S2). They also
report a short-range exclusion when the predicted paths miss
(Fig. S3B). Their simulation notes clip the force to a maximum.
The cap and extra clearance used here come from the Robot SF tests.
[Paper](https://doi.org/10.1103/PhysRevLett.113.238701) ·
[Supplement](https://arxiv.org/pdf/1412.1082#page=9) ·
[Simulation notes, slide 21](https://media.gdcvault.com/gdc2015/presentations/Karamouzas_Ioannis_ForceBasedAnticipatory.pdf#page=21)

The force register records the avoidance cap, the extra clearance and
the contact rule with its braking limit. The `karamouzas_2014_ttc_v1`
selector names the TTC force law. The register identifies this calibration
and its `stopping_distance_v1` braking rule. Use the register from the
same revision as the simulation when comparing runs.
The SHA-256 digest of `ttc_robot_force_register()` serialized as compact,
key-sorted UTF-8 JSON (`ensure_ascii=False`) changed from
`ac21a510322d6b9358f2226468466f1dc705c11ec2afa9f246f0753319dff6b9`
to `4bf4dfb19baf3734445e0161104b1553852bbcccddc8a66eb3a4c58af8e5443f`.
[Force profile](../../dev/foundation_pedestrian_robot_profile.md)

## Reaction delay and line of sight

By default a pedestrian reacts to the current robot position and velocity, and it does so
through walls. Two settings change what the pedestrian perceives, not the force law.
`pedestrian_robot_reaction_delay_s` makes the force read the robot state of that many
seconds earlier, a whole number of simulation steps; during the first steps of an episode
the pedestrian reacts to the robot's starting state. `pedestrian_robot_line_of_sight`
removes the force for a pedestrian whose straight line to the robot centre crosses a wall.
Braking for a robot at rest and collision checks still use the current robot. The per-row
force record names either setting only when it is set. The `_ped_late_reaction` arm of the
[campaign analysis plan](../../../configs/benchmarks/campaign_v0_2_0_analysis.md) uses a
0.5 s delay; no arm uses line of sight.
