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
register defines the TTC energy scale and horizon, while `robot_config.radius`
sets the simulated robot footprint. Select the inverse-cubic law to tune its
coefficient or distance margin. Episode provenance records the selected TTC
law and body radii. The effective-physics witness also carries the TTC register.

Let `r` be the vector from the robot centre to the pedestrian centre,
`v` the pedestrian velocity minus the robot velocity, and `R` the sum
of their effective radii. Time to collision `tau` is the first positive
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
authors' GDC 2015 implementation notes, slide 21. The cap value is
5 m/s², inherited from the local HSFM TTC prototype and without a
literature value. It applies before the existing per-pedestrian response
multiplier. Outside the horizon, with no future collision, or at an exact
graze, the anticipatory term is zero. At contact or overlap the model
uses the cap in the outward direction. Exact coincident centres give
zero because they have no outward direction. The effective-physics
witness records the selected law and register.
[Implementation notes](https://media.gdcvault.com/gdc2015/presentations/Karamouzas_Ioannis_ForceBasedAnticipatory.pdf#page=21)

A standing robot still gives a finite time to collision when the pedestrian is
walking toward it. Its avoidance can therefore differ from the
comparison law, which uses only centre distance. The comparison retains
the existing inverse-cubic coefficient 10 and a 2 m activation margin
beyond the two radii. Both values are inherited. The original
pedestrian–wall and pedestrian–pedestrian contact projection continues
to enforce clearance between those bodies. Robot–pedestrian contact
remains a collision outcome in the benchmark.
