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

One pedestrian could still overlap a stopped robot in the doorway
probe when the wall also shaped its path. The contact solver now
includes the physical disc of a robot with zero translational speed.
It limits the part of the pedestrian's motion directed into that
disc. The benchmark checks the physical bodies after the robot
executes its next command, so a moving robot can still hit a walker.

Karamouzas, Skinner and Guy predict contact by extrapolating the paths
of two discs in the supplement to their 2014 paper (Eq. S2). They also
report a short-range exclusion when the predicted paths miss
(Fig. S3B). Their simulation notes clip the force to a maximum.
The cap and extra clearance used here come from the Robot SF tests.
[Paper](https://doi.org/10.1103/PhysRevLett.113.238701) ·
[Supplement](https://arxiv.org/pdf/1412.1082#page=9) ·
[Simulation notes, slide 21](https://media.gdcvault.com/gdc2015/presentations/Karamouzas_Ioannis_ForceBasedAnticipatory.pdf#page=21)

The [force register](../../dev/foundation_pedestrian_robot_profile.md)
records both values and the contact rule. Its checksum changes. Use the register
from the same revision as the simulation when comparing runs.
