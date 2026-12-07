# Pedestrian wall laws `wall_point_exponential_v4` (opt-in)

This page describes two opt-in laws for the force that walls exert on
simulated pedestrians. They are candidates for benchmark release 0.1.0. The
released law (`legacy_shifted_gradient_v1`) stays the default; nothing changes
unless a law is selected by name.

## The laws

A pedestrian is a disc of radius `r`. Each wall point that acts on it pushes it
away, along the line from that point to the disc centre, with the acceleration
`a * exp(-d_w / b)`. The decay length is `b = 0.1 m` in both laws. They differ
in the strength `a` and in where the distance `d_w` starts:

| Law | `a` | `d_w` measured from | Force at body contact (`r` = 0.28 m) | Cut at |
| --- | --- | --- | --- | --- |
| `wall_point_exponential_v4` | 10 m/s^2 | disc centre | 0.61 m/s^2 | 0.8 m from the centre |
| `wall_point_exponential_v4_body_edge` | 3 m/s^2 | body edge | 3.0 m/s^2 | 0.5 m from the edge |

- **`wall_point_exponential_v4`** is the wall term as Moussaid et al. (2010)
  print it: "an exponentially decaying function of the distance perpendicular
  to the boundary", with "a = 10 and b = 0.1", which "reflect that the wall
  repulsion extends over 30 cm". That paper is the model the simulator's
  pedestrian forces follow, and its walkers are points, so the distance starts
  at the centre. Nothing is reinterpreted.
- **`wall_point_exponential_v4_body_edge`** takes `a = 3` from Moussaid et al.
  (2009) and measures the distance from the body edge, as Helbing, Farkas and
  Vicsek (2000) do. Measuring from the edge is a modelling choice, not a
  published value: in the papers' own convention it equals a strength of
  49 m/s^2 at `r` = 0.28 m.

Neither paper fitted these values to wall data; both adopted them.

**Which wall points act.** Maps store walls as line segments. The released law
adds one force per segment, so a wall block with four sides, or a wall cut into
pieces, pushes several times. Both new laws take the points where the distance
to the wall outline has a local minimum: the foot of the perpendicular on a
segment, or a corner that is the nearest point of every segment meeting there.
A point hidden behind another segment does not act. One straight or convex
piece of wall therefore pushes once, from its nearest point, as in Helbing and
Molnar (1995). Two walls that meet in a room corner push twice, a sum over
walls as in Helbing, Farkas and Vicsek (2000).

Select a law with `SimulationSettings(obstacle_force_law="wall_point_exponential_v4")`
or `ObstacleForceConfig.law_version`. The default obstacle factor of 10 scales
the stored amplitudes (1.0 and 0.3) to the published 10 and 3 m/s^2.

## Acceptance cases

`scripts/validation/wall_law_acceptance.py` runs the cases below for any law and
prints one table per law. `tests/validation/test_wall_law_acceptance.py` asserts
them for both new laws and uses the released law as the control that must fail.
Only development seeds (1001-1200, 4001-4600) are accepted.

```bash
uv run python scripts/validation/wall_law_acceptance.py --radius 0.28 \
  --laws legacy_shifted_gradient_v1,wall_point_exponential_v4,wall_point_exponential_v4_body_edge
```

Results at radius 0.28 m and desired speed 1.3 m/s (30 seeds 1001-1030 for the
single-walker cases, 10 seeds 4001-4010 for the flow):

| Case | Published reference | Released law | `v4` | `v4_body_edge` |
| --- | --- | --- | --- | --- |
| One walker, door 0.8 / 0.9 / 1.0 m | passes; slows about 0.12-0.16 m/s (Wilmut et al. 2015, read from Fig. 3) | 0/30 pass; stops 1.9 m before the door | 30/30 pass; slows 0.03 / 0.02 / 0.01 m/s | 30/30 pass; slows 0.12 / 0.07 / 0.04 m/s |
| 60 walkers, bottleneck 0.8-1.2 m | 1.61 / 1.86 / 1.90 / 1.93 / 1.97 persons/(m s) (Seyfried et al. 2009, Table 2) | 0.01-0.21; 1-25 of 60 cross | 1.19 / 1.40 / 1.59 / 1.70 / 1.67; 60 of 60 cross | 1.20 / 1.40 / 1.51 / 1.62 / 1.66; 60 of 60 cross |
| Walker starting 0.05 m from a corridor wall | lost width 0.20-0.25 m per corridor wall (Weidmann 1993) | pushed 2.2 m, to the middle of a 5 m corridor | ends 0.39 m from the wall | ends 0.50 m from the wall |
| Walker 1 m from a corridor wall | keeps its line | pushed 1.2 m sideways | keeps its line | keeps its line |
| Wall corner | no stop, no oscillation | 0/30 get round | 30/30; lowest speed 0.95 m/s | 30/30; lowest speed 0.94 m/s |
| Door 1.0 m, robot held still 2.5 m beside the path | - | 0/30 pass; robot share 0 | 30/30 pass; wall brakes 0.04, robot 0.20 m/s^2 | 30/30 pass; wall brakes 0.20, robot 0.21 m/s^2 |
| Head-on at a wall, no contact rule | stops at the wall | stops 0.58 m in front | enters the wall by 0.27 m | enters the wall by 0.11 m |

The flow case uses a contact stand-in, because the simulator has no contact
rule yet (decision D-008). Without it bodies overlap and the flow is too high
(2.59 and 2.12 persons/(m s) at 1.0 m).

In the benchmark simulator, with the robot held still, the walker of the
doorway slice passes the 2.2 m and 2.8 m doors under both new laws. Under the
released law it stops 2.25 m and 1.97 m in front of them, with the robot's push
on or off.

## What the laws do not do

- They do not keep bodies out of walls (last table row). The contact rule of
  D-008 is required; with the stand-in the overlap is 0.
- They do not set the bottleneck flow. With no wall force at all the flow is
  the same (1.18-1.69 persons/(m s)). The flow follows the body radius: 92-102 %
  of the measured flow at 0.25 m, 74-88 % at 0.28 m, 57-77 % at 0.30 m. At
  0.40 m at most 5 of 60 walkers get through.
- A goal placed on the door plane blocks the door: 26 of 60 cross, against 60
  of 60 when walkers aim at a line 0.3 m past the plane.

## Sources

- Helbing, D., Molnar, P. (1995). Social force model for pedestrian dynamics.
  Physical Review E 51(5), 4282-4286. doi:10.1103/PhysRevE.51.4282
- Helbing, D., Farkas, I., Vicsek, T. (2000). Simulating dynamical features of
  escape panic. Nature 407, 487-490. doi:10.1038/35035023
- Moussaid, M., Helbing, D., Garnier, S., Johansson, A., Combe, M., Theraulaz, G.
  (2009). Experimental study of the behavioural mechanisms underlying
  self-organization in human crowds. Proceedings of the Royal Society B
  276(1668), 2755-2762. doi:10.1098/rspb.2009.0405
- Moussaid, M., Perozo, N., Garnier, S., Helbing, D., Theraulaz, G. (2010). The
  walking behaviour of pedestrian social groups and its impact on crowd
  dynamics. PLoS ONE 5(4), e10047. doi:10.1371/journal.pone.0010047
- Seyfried, A., Passon, O., Steffen, B., Boltes, M., Rupprecht, T., Klingsch, W.
  (2009). New insights into pedestrian flow through bottlenecks. Transportation
  Science 43(3), 395-406. doi:10.1287/trsc.1090.0263
- Weidmann, U. (1993). Transporttechnik der Fussgaenger. Schriftenreihe des IVT
  90, ETH Zuerich, 2nd edition.
- Wilmut, K., Du, W., Barnett, A. L. (2015). How do I fit through that gap?
  Navigation through apertures in adults with and without developmental
  coordination disorder. PLOS ONE 10(4), e0124695.
  doi:10.1371/journal.pone.0124695
