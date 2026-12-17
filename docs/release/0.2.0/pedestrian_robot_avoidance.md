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

## Braking for a stopped robot

A pedestrian who can brake in time aims to stop 0.36 m from the robot's
surface. With radii of 0.35 m and 0.28 m the centres are then 0.99 m apart.
The gap is a modelling choice based on the illustrative passing distance in
[Neggers et al. (2022), §2.3](https://doi.org/10.3389/frobt.2022.915972).
The study measured comfort during passing. It did not measure stopping distances.

Below 0.05 m/s the simulator treats the robot as a fixed disc. It checks
the approach one preferred gap earlier and reserves that gap once when
limiting inward speed. A stationary walker retains the reserve against
crowd pressure and can still move away.

A glancing approach keeps the physical braking limit only when the proposed
line misses the robot and the pedestrian has room to brake along it. The
simulator checks the full width of the pedestrian against walls, obstacle
edges and other bodies at their current positions. It checks one step at
the pedestrian's speed cap plus the distance needed to brake from that speed.
This lets a wall block a pass even when the next step is clear. The collision
check still uses both physical radii, and the 0.50 m near-miss band includes
the intended stop.

The episode's effective physics record gives the installed rule, its activation
and the gap in the time-to-collision (TTC) register. The foundation model uses
`stopping_distance_with_gap_v3` when the gap is positive. For development,
set `simulation_config.stopped_robot_surface_gap_m` to zero to recover
`stopping_distance_v1`, or to 0.18 m for the intermediate comparison.
The inattentive arm and both non-yielding encounters disable stopped-robot
braking. The legacy plant has no fixed-disc projection.
The [force profile](../../dev/foundation_pedestrian_robot_profile.md) still uses
`karamouzas_2014_ttc_v1` and its separate 0.06 m prediction margin.

The original force calibration has a separate record in [#10717](https://github.com/ll7/robot_sf_ll7/pull/10717).
The SHA-256 digest of `ttc_robot_force_register()` serialized as compact,
key-sorted UTF-8 JSON (`ensure_ascii=False`) changed in that revision from
`ac21a510322d6b9358f2226468466f1dc705c11ec2afa9f246f0753319dff6b9`
to `4bf4dfb19baf3734445e0161104b1553852bbcccddc8a66eb3a4c58af8e5443f`.

## Passing a stopped robot

A walker on a direct collision course needs a side to aim for. In the
foundation model the walker checks the path to the next waypoint at the
desired walking speed. Steering starts if the robot appears to be at rest
and that path would enter the prediction margin within three seconds.

The walker aims along a tangent, a line that just skirts the robot and
the desired gap. The line joins a path parallel to the original direction
past the robot. Both legs must leave room for the walker's whole body
beside walls and other walkers at their current positions. The walker
tries the 0.36 m gap first, then the smaller prediction margin and finally
body clearance. At each gap the shorter detour takes priority. Equal
detours favour the walker's left.

The walker keeps that side until clear or until the robot appears to
move again. When a path closes, the walker can wait. The waypoint stays
unchanged throughout. The change in desired direction and the existing
avoidance force share the heading weight and the 2.9 m/s² cap. The
contact solver still applies the current-state braking rule separately.

A blocked walker can be drifting sideways when the robot starts moving
again. The measured velocity may then predict no collision even though
walking straight toward the waypoint would bring the bodies together.
The walker releases the passing side on seeing the restart. A walker
who had to wait and is still inside the preferred gap checks the route
at the desired speed against the robot's perceived motion. While that
route still predicts a conflict, the walker aims to remove only the
inward part of the desired velocity. This response uses the same weight
and cap. It ends when the path clears or the gap opens. Crowd pressure
can still push the walker toward the robot.

The effective physics record identifies this rule as `clear_tangent_v2`.
For a development comparison with braking alone, set
`simulation_config.stopped_robot_steering` to false. The legacy plant,
the inattentive arm and both non-yielding scenes have no steering.

## Reaction delay and line of sight

By default a pedestrian reacts to the current robot position and velocity, and it does so
through walls. Two settings change what the pedestrian perceives, not the force law.
`pedestrian_robot_reaction_delay_s` makes both steering and the force read the robot state of that many
seconds earlier, a whole number of simulation steps; during the first steps of an episode
the pedestrian reacts to the robot's starting state. `pedestrian_robot_line_of_sight`
removes the force for a pedestrian whose straight line to the robot centre crosses a wall.
Braking for a robot at rest and collision checks still use the current robot. The per-row
force record names either setting only when it is set. The `_ped_late_reaction` arm of the
[campaign analysis plan](../../../configs/benchmarks/campaign_v0_2_0_analysis.md) uses a
0.5 s delay; no arm uses line of sight.
