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
edges and other bodies at their current positions. A wall that the pedestrian already
touches turns it along that wall and does not block the way. It checks one step at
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

## Passing a robot at rest

The avoidance force pushes a pedestrian sideways but cannot choose a side. In a 1.80 m footway
a pedestrian entered the 0.20 m gap between a resting robot and the wall and stood there until the
episode ended, with 0.90 m free on the other side. A pedestrian also waited without end when its next
scripted waypoint lay under the robot. People go around a standing person and on.
[Moussaïd et al. (2009), condition 2](https://doi.org/10.1098/rspb.2009.0405)

When the straight way to the target meets a robot at rest within the 3 s horizon, the pedestrian
now heads for the shortest way around it on which its body fits between robot and walls. The way may first
round one wall corner. A pedestrian who touches a wall in front of its target looks along that wall. It aims for
the middle of the free room, but no more than 0.36 m from the robot's surface, and keeps that gap instead of the
preferred stopping gap while it follows the way. It keeps
its side until the straight way is clear again. A tie goes to the right. If the body fits on neither side, the pedestrian stops 0.36 m short as before. Other people on the way are left to the
existing force between pedestrians, so a crowd can still close the free side.

A scripted waypoint counts as passed when a resting robot occupies it, the pedestrian has come within
its arrival radius of the 0.36 m gap and its body clears the walls on the way to the
following waypoint, straight or around the robot. A dwell at the
waypoint then takes place beside the robot: the pedestrian brakes at 2.5 m/s² toward the 0.36 m gap and waits where it
stands. A final target is never skipped.

The rule is active together with the braking rule for a resting robot, so the inattentive arm, both
non-yielding encounters and the legacy plant do not use it. The physics record names it as
`resting_robot_passing_rule`. The [fault sheets](../../analysis/people_and_escape_checks.md) give the
requirement, the proof and the controls.

## Reaction delay and line of sight

By default a pedestrian reacts to the current robot position and velocity, and it does so
through walls. Two settings change what the pedestrian perceives, not the force law.
`pedestrian_robot_reaction_delay_s` makes the force read the robot state of that many
seconds earlier, a whole number of simulation steps; during the first steps of an episode
the pedestrian reacts to the robot's starting state. `pedestrian_robot_line_of_sight`
removes the force for a pedestrian whose straight line to the robot centre crosses a wall.
Braking for a robot at rest and collision checks still use the current robot. The way around a
resting robot follows the delayed state, as the force does. The per-row
force record names either setting only when it is set. The `_ped_late_reaction` arm of the
[campaign analysis plan](../../../configs/benchmarks/campaign_v0_2_0_analysis.md) uses a
0.5 s delay; no arm uses line of sight.

## Switching off one part of the response

Two settings serve counter-experiments. Both default to true and appear in the physics record only
when off. People change their path and their speed as separate adjustments when they avoid someone
([Huber et al. 2014](https://doi.org/10.1371/journal.pone.0089589)), so the switches divide the
response there.

| Setting | Off removes | Stays |
| --- | --- | --- |
| `pedestrian_robot_steering` | the part of the avoidance force across the walking direction, the way around a resting robot, a waypoint under it counting as passed, and the slide along its body | every change of speed |
| `pedestrian_robot_braking` | the part of the force along the walking direction, slowing as well as hurrying, and the stop in front of a resting robot | stepping aside |

The walking direction is the velocity above 0.1 m/s and otherwise the way to the target, as in the
heading weight. With both off, pedestrians take the same path as with
`prf_config.is_active: false`.
