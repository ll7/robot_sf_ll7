# Robot motion and pedestrian avoidance in 0.2.0

The foundation wall profiles select `karamouzas_2014_ttc_v1` for the
pedestrian response to the robot. To compare the two laws on the same
plant, set `simulation_config.pedestrian_robot_force_law` to
`inverse_cubic_center_distance_v1`. The unmodified 0.0.8 scenario matrix
still selects the historical law by default. The selector can also be
set explicitly on other Social Force configurations.

With TTC selected, `simulation_config.prf_config.is_active` enables or
disables the term. The scenario loader rejects `force_multiplier`,
`activation_threshold` and `robot_radius` in that block. The versioned
register defines the TTC energy scale, horizon, acceleration cap and margin,
while `robot_config.radius`
sets the simulated robot footprint. Select the inverse-cubic law to tune its
coefficient or distance margin. Episode provenance records the selected TTC
law and body radii. The effective-physics witness also carries the TTC register.

Let `r` be the vector from the robot centre to the pedestrian centre,
`v` the pedestrian velocity minus the robot velocity, and `R` the sum
of their body radii plus the 0.06 m clearance margin. Time to collision
`tau` is the first positive
root of `|r + tau*v| = R`. The model uses the realized robot velocity in
world coordinates at the same instant as the pedestrian state. The
acceleration is the negative spatial gradient of the interaction energy.

```text
E = k exp(-tau/tau0) / tau^2
D = (r · v)^2 - |v|^2 (|r|^2 - R^2)
a_ped = k exp(-tau/tau0) (2/tau + 1/tau0) / tau^2 * (r + tau*v) / sqrt(D)
```

This is Eq. (2)–(3) and supplemental Eq. (S2) in Karamouzas, Skinner
and Guy, *Universal Power Law Governing Pedestrian Interactions*,
Phys. Rev. Lett. **113**, 238701 (2014). The supplement, section
“Simulation Results”, gives `k = 1.5` and `tau0 = 3 s`. The simulator
interprets the gradient as acceleration, so `k` has units of m².
The source fit is for human pairs. Applying the same coefficients when
one body is a robot is a modeling choice. Interactions between
pedestrians continue to use the foundation's Social Force term.
[Article](https://doi.org/10.1103/PhysRevLett.113.238701) ·
[Supplement, p. 5](https://arxiv.org/pdf/1412.1082#page=10)

The cutoff at `tau = 3 s` and the use of an acceleration cap follow the
authors' GDC 2015 implementation notes, slide 21. The 2.9 m/s² cap
exceeds the nominal goal acceleration from rest, 2.6 m/s² at a desired
speed of 1.30 m/s and a relaxation time of 0.5 s. The
[0.2.0 release note](../release/0.2.0/pedestrian_robot_avoidance.md)
records how the cap and margin were selected for the 0.1 s step.
[Implementation notes](https://media.gdcvault.com/gdc2015/presentations/Karamouzas_Ioannis_ForceBasedAnticipatory.pdf#page=21)
[Relaxation time](../../fast-pysf/pysocialforce/config.py#L496)

After the cap, the simulator multiplies the acceleration by
`w = (1 + cos(phi)) / 2`. The angle `phi` is measured between the
pedestrian's heading and the direction from the pedestrian to the robot.
The weight is 1 straight ahead, 0.5 at the side and 0 directly behind.
This follows Helbing & Johansson's angular weighting (2009, Eqs. 10–11),
with the author choosing `lambda = 0` to model zero response directly
behind. Example fitted values in pedestrian studies span 0.06–0.29 for the
elliptical and collision-prediction models cited below.
[Angular weighting and elliptical fit](https://arxiv.org/pdf/1309.1609#page=7)
[Collision-prediction fit, Table 3](https://zanlungo.github.io/docs/papers/2011_epl.pdf#page=7)

The heading follows the pedestrian's velocity above 0.1 m/s and points
toward the current goal or waypoint at lower speeds and at the threshold.
If there is no distinct, finite goal direction, the model uses full weight.
The existing per-pedestrian response multiplier then applies. Outside the
horizon or with no crossing into the avoidance radius, the anticipatory
term is zero. Inside or on that radius the TTC term uses the weighted
cap in the outward direction. Exact coincident centres give zero.
The effective-physics witness includes the cap, margin, angular weight
and their sources.

A standing robot still gives a finite time to collision when the pedestrian is
walking toward it. Its avoidance can therefore differ from the
comparison law, which uses only centre distance. The comparison retains
the existing inverse-cubic coefficient 10 and a 2 m activation margin
beyond the two radii. Both values are inherited. With the TTC force
active, the contact solver also considers the physical disc of each
robot at rest, that is, slower than `ROBOT_REST_SPEED_M_S = 0.05` m/s. Contact
attribution uses the same speed to call a contact passive. A slow robot still
uses its realized velocity in TTC. The projection limits inward
speed so that one step of travel plus the braking distance fits in
the current body gap: `v * dt + v² / (2a) ≤ gap`, with the solver's clearance
margin reserved. If the pedestrian's previous inward speed exceeds
that limit by more than `a * dt`, the projection allows the residual
inward speed after one step of braking. The braking cap `a = 2.5 m/s²`
uses the mean magnitude measured during abrupt pedestrian stops. A
step can still end in body contact when the available braking is
insufficient. Overlaps within 1 nm of contact keep the constraint at
zero available gap. The benchmark checks the physical bodies after
the robot applies its action.
[Parisi, Negri and Bruno (2016), Table II](https://link.aps.org/pdf/10.1103/PhysRevE.94.022318#page=7)
